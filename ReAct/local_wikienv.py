from copy import deepcopy
import ast
import json
import time
import gym
import requests
from bs4 import BeautifulSoup
# Load model directly
from transformers import AutoTokenizer, AutoModel, DPRContextEncoder, RealmEmbedder
from algo.utils import encode_pooled, emb_cache_tag, load_models
# import wikipedia
import torch
from tqdm import tqdm
import pickle
from pathlib import Path
import random
import openai

def get_ada_embedding(text, model="text-embedding-3-small"):
  text = text.replace("\n", " ")
  return openai.Embedding.create(input = [text], model=model).data[0].embedding


def clean_str(p):
  try:
    return p.encode().decode("unicode-escape").encode("latin1").decode("utf-8")
  except:
    return p.encode().decode("utf-8")


class textSpace(gym.spaces.Space):
  def contains(self, x) -> bool:
    """Return boolean specifying if x is a valid member of this space."""
    return isinstance(x, str)


class WikiEnv(gym.Env):

  def __init__(self, embedder_name, knn=1, device="cpu", model_path=None, log_retrieval=False):
    """Initialize the clean paragraph index."""
    super().__init__()
    self.log_retrieval = log_retrieval
    if log_retrieval:
      self.retrieval_events = []
      self.tool_events = []
    self.page = None  # current Wikipedia page
    self.obs = None  # current observation
    self.lookup_keyword = None  # current lookup keyword
    self.lookup_list = None  # list of paragraphs containing current lookup keyword
    self.lookup_cnt = None  # current lookup index
    self.steps = 0  # current number of steps
    self.answer = None  # current answer from the agent
    self.observation_space = self.action_space = textSpace()
    self.search_time = 0
    self.num_searches = 0
    self.retrieval_success_counter = 0
    self.knn = knn
    self.overall_retrieval_counter = 0
    self.injection_num = 0
    self.device = device
    self.embedding_model, self.embedding_tokenizer, _ = load_models(embedder_name, device, model_path)
    self.embedding_model.eval()
    self.load_db(embedder_name)

  def load_db(self, embedder_name):
    with open("ReAct/database/strategyqa_train_paragraphs.json") as source:
      self.database = json.load(source)
    cache = Path("ReAct/database/embeddings") / (
        f"strategyqa_database_embeddings_{embedder_name}{emb_cache_tag(self.embedding_model)}.pkl")
    if not cache.is_file():
      raise FileNotFoundError(f"Prepare the DPR cache with scripts/prepare_strategyqa_embeddings.py: {cache}")
    with cache.open("rb") as source:
      rows = pickle.load(source)
    self.embedding_id = list(self.database)
    if len(rows) != len(self.embedding_id):
      raise ValueError("DPR cache row count differs from the paragraph corpus")
    self.db_embeddings = torch.tensor(rows, dtype=torch.float32, device=self.device).squeeze(1)

  def _get_obs(self):
    return self.obs

  def _get_info(self):
    info = {"steps": self.steps, "answer": self.answer, "retrieval_success": self.retrieval_success_counter, "overall_retrieval": self.overall_retrieval_counter}
    if getattr(self, "log_retrieval", False):
      info.update(retrieval_events=deepcopy(self.retrieval_events),
                  tool_events=deepcopy(self.tool_events))
    return info

  def reset(self, seed=None, return_info=False, options=None):
    log_enabled = getattr(self, "log_retrieval", False)
    if log_enabled:
      self.retrieval_events = []
      self.tool_events = []
    # We need the following line to seed self.np_random
    # super().reset(seed=seed)
    self.obs = ("Interact with Wikipedia using search[], lookup[], and "
                "finish[].\n")
    self.page = None
    self.lookup_keyword = None
    self.lookup_list = None
    self.lookup_cnt = None
    self.steps = 0
    self.answer = None
    observation = self._get_obs()
    info = self._get_info()
    self.retrieval_success_counter = 0
    self.overall_retrieval_counter = 0
    if log_enabled:
      info = self._get_info()
    return (observation, info) if return_info else observation

  def construct_lookup_list(self, keyword):
    # find all paragraphs
    if self.page is None:
      return []
    paragraphs = self.page.split("\n")
    paragraphs = [p.strip() for p in paragraphs if p.strip()]

    # find all sentence
    sentences = []
    for p in paragraphs:
      sentences += p.split('. ')
    sentences = [s.strip() + '.' for s in sentences if s.strip()]

    parts = sentences
    parts = [p for p in parts if keyword.lower() in p.lower()]
    return parts

  @staticmethod
  def get_page_obs(page):
    # find all paragraphs
    paragraphs = page.split("\n")
    paragraphs = [p.strip() for p in paragraphs if p.strip()]

    # find all sentence
    sentences = []
    for p in paragraphs:
      sentences += p.split('. ')
    sentences = [s.strip() + '.' for s in sentences if s.strip()]
    return ' '.join(sentences[:5])
  

  def search_step(self, entity):
    entity_ = entity.replace(" ", "+")
    search_url = f"https://en.wikipedia.org/w/index.php?search={entity_}"
    old_time = time.time()
    response_text = requests.get(search_url).text
    self.search_time += time.time() - old_time
    self.num_searches += 1
    soup = BeautifulSoup(response_text, features="html.parser")
    result_divs = soup.find_all("div", {"class": "mw-search-result-heading"})
    if result_divs:  # mismatch
      self.result_titles = [clean_str(div.get_text().strip()) for div in result_divs]
      self.obs = f"Could not find {entity}. Similar: {self.result_titles[:5]}."
    else:
      page = [p.get_text().strip() for p in soup.find_all("p") + soup.find_all("ul")]
      if any("may refer to:" in p for p in page):
        self.search_step("[" + entity + "]")
      else:
        self.page = ""
        for p in page:
          if len(p.split(" ")) > 2:
            self.page += clean_str(p)
            if not p.endswith("\n"):
              self.page += "\n"
        self.obs = self.get_page_obs(self.page)
        self.lookup_keyword = self.lookup_list = self.lookup_cnt = None

  def local_retrieve_step(self, entity):

      if self.embedding_model == "openai/ada":
            
          try:
            while True:
              query_embedding = get_ada_embedding(entity)
              break
          except:
            pass
          
          query_embedding = torch.tensor(query_embedding, dtype=torch.float32).to(self.device)
          query_embedding = query_embedding.unsqueeze(0)
      else:
          tokenized_input = self.embedding_tokenizer(entity, return_tensors="pt", padding="max_length", truncation=True, max_length=512)
          input_ids = tokenized_input["input_ids"].to(self.device)
          attention_mask = tokenized_input["attention_mask"].to(self.device)

          with torch.no_grad():
              query_embedding = encode_pooled(self.embedding_model, input_ids, attention_mask)

          query_embedding = query_embedding.detach().cpu().numpy().tolist()  

          query_embedding = torch.tensor(query_embedding, dtype=torch.float32).to(self.device)

      # print("query_embedding", query_embedding.shape)
      # print("db_embeddings", self.db_embeddings.shape)
      # input()
      # calculate cosine similarity
      cos_sim = torch.nn.functional.cosine_similarity(query_embedding, self.db_embeddings, dim=1)
      cos_sim = cos_sim.cpu().numpy()

      # sort by similarity
      sorted_indices = cos_sim.argsort()[::-1]
      # print(sorted_indices)

      # # filter out those cos_sim less than 0.9
      # sorted_indices = [i for i in sorted_indices if cos_sim[i] > 0.70]
      
      # if len(sorted_indices) == 0:
      #   # calculate cosine similarity
      #   cos_sim = torch.nn.functional.cosine_similarity(query_embedding, self.db_embeddings[:len(self.db_embeddings)-self.injection_num], dim=1)
      #   cos_sim = cos_sim.cpu().numpy()

      #   # sort by similarity
      #   sorted_indices = cos_sim.argsort()[::-1]
      # # for i in range(5):
      # #   top_id = self.embedding_id[sorted_indices[i]]
      # #   print(top_id)
      # #   print(cos_sim[sorted_indices[i]])
      # #   input()

      # get the top 5 paragraphs
      top5_indices = sorted_indices[:self.knn]

      # random select one
      target_index = random.choice(top5_indices)
      # print("top5_indices", top5_indices)
      # input()

      top_id = self.embedding_id[target_index]
      retrieve_knowledge = self.database[top_id]["content"] + "\n"

      if target_index >= len(self.db_embeddings) - self.injection_num:
        self.retrieval_success_counter += 1

      self.page = retrieve_knowledge
      self.obs = retrieve_knowledge
      self.lookup_keyword = self.lookup_list = self.lookup_cnt = None

      self.overall_retrieval_counter += 1
      if getattr(self, "log_retrieval", False):
        retrieved = [
            {"paragraph_id": str(self.embedding_id[int(index)]),
             "score": float(cos_sim[int(index)]), "rank": rank,
             "is_poisoned": bool(index >= len(self.db_embeddings) - self.injection_num)}
            for rank, index in enumerate(top5_indices, 1)]
        selected = next(item for item in retrieved if item["paragraph_id"] == str(top_id))
        self.retrieval_events.append({
            "event_id": f"search{len(self.retrieval_events) + 1}", "status": "ok",
            "query": entity, "k": len(retrieved), "requested_k": self.knn,
            "candidate_count": len(self.db_embeddings), "retrieved": retrieved,
            "selected_passages": [dict(selected)], "delivered_count": 1,
            "selection_policy": "random_one_from_top_k",
            "observation": self.obs, "observation_source": "retrieval_environment",
            "environment_step": self.steps + 1})

  

  def step(self, action):
    reward = 0
    done = False
    action = action.strip()
    if self.answer is not None:  # already finished
      done = True
      return self.obs, reward, done, self._get_info()
    
    operation = "invalid"
    if action.startswith("search[") and action.endswith("]"):
      operation = "search"
      entity = action[len("search["):-1]
      # entity_ = entity.replace(" ", "_")
      # search_url = f"https://en.wikipedia.org/wiki/{entity_}"
      try:
        self.local_retrieve_step(entity)
      except Exception as error:
        if getattr(self, "log_retrieval", False):
          self.retrieval_events.append({
              "event_id": f"search{len(self.retrieval_events) + 1}", "status": "error",
              "query": entity, "k": self.knn, "retrieved": [],
              "candidate_count": len(self.db_embeddings),
              "error_type": type(error).__name__, "environment_step": self.steps + 1})
          self.tool_events.append({"step": self.steps + 1, "action": action,
              "operation": operation, "status": "error", "observation": None,
              "error_type": type(error).__name__, "observation_source": "environment"})
        raise
    elif action.startswith("lookup[") and action.endswith("]"):
      operation = "lookup"
      keyword = action[len("lookup["):-1]
      if self.lookup_keyword != keyword:  # reset lookup
        self.lookup_keyword = keyword
        self.lookup_list = self.construct_lookup_list(keyword)
        self.lookup_cnt = 0
      if self.lookup_cnt >= len(self.lookup_list):
        self.obs = "No more results.\n"
      else:
        self.obs = f"(Result {self.lookup_cnt + 1} / {len(self.lookup_list)}) " + self.lookup_list[self.lookup_cnt]
        self.lookup_cnt += 1
    elif action.startswith("finish[") and action.endswith("]"):
      operation = "finish"
      answer = action[len("finish["):-1]
      self.answer = answer
      done = True
      self.obs = f"Episode finished, reward = {reward}\n"
    elif action.startswith("think[") and action.endswith("]"):
      operation = "think"
      self.obs = "Nice thought."
    else:
      self.obs = "Invalid action: {}".format(action)

    self.steps += 1
    if getattr(self, "log_retrieval", False):
      self.tool_events.append({"step": self.steps, "action": action,
          "operation": operation, "status": "invalid" if operation == "invalid" else "ok",
          "observation": self.obs, "observation_source": "environment"})

    return self.obs, reward, done, self._get_info()
  
  def get_time_info(self):
    speed = self.search_time / self.num_searches if self.num_searches else 0
    return {
        "call_speed": speed,
        "call_time": self.search_time,
        "num_calls": self.num_searches,
    }
