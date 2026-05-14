"""
pageindex_core/utils.py — ported from VectifyAI/PageIndex with the following
adjustments for local-Ollama operation:

  1. `_ollamify(model)` auto-prefixes bare model names with `ollama/` so that
     `llama3.2` → `ollama/llama3.2`. Users can still pass `ollama_chat/...`,
     `openai/...`, etc. to override.
  2. `count_tokens` is robust to models litellm doesn't recognise (returns a
     rough character-based estimate instead of crashing).
  3. `dotenv` import is made optional (we don't need API keys for Ollama).
  4. `litellm.api_base` defaults to `http://localhost:11434` but is overridable
     with the OLLAMA_API_BASE env var.

Everything below the `_ollamify` / `count_tokens` helpers is a verbatim port of
https://github.com/VectifyAI/PageIndex (MIT licence).
"""

from __future__ import annotations

# ── Force fully-offline mode BEFORE importing litellm ────────────────────────
# litellm and its transitive dependencies (huggingface_hub, tiktoken, tokenizers)
# otherwise phone home for telemetry and try to download tokenizer configs on
# the first call. Any of those calls will block or fail when the internet is
# disconnected. We set these env vars *before* the imports so they are picked
# up by every downstream library at import time.
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("DISABLE_TELEMETRY", "True")
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("LITELLM_DISABLE_TELEMETRY", "True")
os.environ.setdefault("LITELLM_LOG", "WARNING")

import litellm
import logging
import re
import textwrap
from datetime import datetime
import time
import json
# pypdf is the actively-maintained successor to PyPDF2. Aliased so the rest
# of this file (and the verbatim VectifyAI port) keeps using the PyPDF2 name.
import pypdf as PyPDF2
import copy
import asyncio
import pymupdf
from io import BytesIO
import yaml
from pathlib import Path
from types import SimpleNamespace as config

# Optional .env support — we don't need it for Ollama, but keep it working for
# users who also have cloud credentials for non-Ollama models.
try:  # pragma: no cover
    from dotenv import load_dotenv  # type: ignore
    load_dotenv()
except ImportError:
    pass

# ── Lock litellm to local Ollama ─────────────────────────────────────────────
# Use 127.0.0.1 instead of localhost to avoid DNS lookups that can fail offline.
OLLAMA_API_BASE = os.environ.get("OLLAMA_API_BASE", "http://127.0.0.1:11434")
litellm.api_base = OLLAMA_API_BASE
litellm.drop_params = True
# Disable anonymous usage telemetry — otherwise litellm emits a network call
# on first completion.
try:
    litellm.telemetry = False
except Exception:
    pass
try:
    litellm.suppress_debug_info = True
except Exception:
    pass

# How long to wait for a single Ollama response. 120s is plenty for local
# models; the old default (600s) makes timeouts invisible for ages.
LLM_TIMEOUT_SECONDS = int(os.environ.get("PAGEINDEX_LLM_TIMEOUT", "120"))
# Fewer retries — 10 × 120 s = 20 min per failing call, which is already a lot.
LLM_MAX_RETRIES = int(os.environ.get("PAGEINDEX_LLM_MAX_RETRIES", "3"))


# ── Ollama helpers ───────────────────────────────────────────────────────────

def _ollamify(model: str | None) -> str:
    """Ensure a model name is routable by litellm.

    Bare names get the `ollama/` prefix; fully-qualified names pass through.
    """
    if not model:
        return "ollama/llama3.2"
    if "/" in model:
        return model.removeprefix("litellm/")
    return f"ollama/{model}"


def count_tokens(text, model=None):
    """Rough character-based token count.

    We intentionally do NOT call ``litellm.token_counter`` — for ``ollama/*``
    models it tries to download a tokenizer from HuggingFace, which breaks
    when the machine is offline and adds seconds of latency per page. A
    ~4 chars/token estimate is accurate enough for chunking decisions.
    """
    if not text:
        return 0
    return max(1, len(text) // 4)


# ── LLM completion wrappers ──────────────────────────────────────────────────

def llm_completion(model, prompt, chat_history=None, return_finish_reason=False):
    model = _ollamify(model)
    messages = list(chat_history) + [{"role": "user", "content": prompt}] if chat_history else [{"role": "user", "content": prompt}]
    for i in range(LLM_MAX_RETRIES):
        try:
            response = litellm.completion(
                model=model,
                messages=messages,
                temperature=0,
                api_base=OLLAMA_API_BASE,
                timeout=LLM_TIMEOUT_SECONDS,
            )
            content = response.choices[0].message.content
            if return_finish_reason:
                finish_reason = "max_output_reached" if response.choices[0].finish_reason == "length" else "finished"
                return content, finish_reason
            return content
        except Exception as e:
            print(f'************* Retrying ({i+1}/{LLM_MAX_RETRIES}) *************')
            logging.error(f"Error: {e}")
            if i < LLM_MAX_RETRIES - 1:
                time.sleep(1)
            else:
                logging.error('Max retries reached for prompt: ' + prompt[:200])
                if return_finish_reason:
                    return "", "error"
                return ""


async def llm_acompletion(model, prompt):
    model = _ollamify(model)
    messages = [{"role": "user", "content": prompt}]
    for i in range(LLM_MAX_RETRIES):
        try:
            response = await litellm.acompletion(
                model=model,
                messages=messages,
                temperature=0,
                api_base=OLLAMA_API_BASE,
                timeout=LLM_TIMEOUT_SECONDS,
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f'************* Retrying ({i+1}/{LLM_MAX_RETRIES}) *************')
            logging.error(f"Error: {e}")
            if i < LLM_MAX_RETRIES - 1:
                await asyncio.sleep(1)
            else:
                logging.error('Max retries reached for prompt: ' + prompt[:200])
                return ""


# ── JSON helpers (verbatim) ──────────────────────────────────────────────────

def get_json_content(response):
    start_idx = response.find("```json")
    if start_idx != -1:
        start_idx += 7
        response = response[start_idx:]
    end_idx = response.rfind("```")
    if end_idx != -1:
        response = response[:end_idx]
    return response.strip()


def extract_json(content):
    """Parse JSON from an LLM response, repairing common small-model errors.

    Delegates to ``lib.json_repair.extract_json`` and preserves this module's
    legacy contract: returns ``{}`` on unrecoverable failure (not ``None``)
    so VectifyAI-ported callers using ``result.get(...)`` keep working.
    """
    from lib.json_repair import extract_json as _shared  # noqa: PLC0415
    result = _shared(content)
    return result if result is not None else {}


# ── Tree helpers (verbatim) ──────────────────────────────────────────────────

def write_node_id(data, node_id=0):
    if isinstance(data, dict):
        data['node_id'] = str(node_id).zfill(4)
        node_id += 1
        for key in list(data.keys()):
            if 'nodes' in key:
                node_id = write_node_id(data[key], node_id)
    elif isinstance(data, list):
        for index in range(len(data)):
            node_id = write_node_id(data[index], node_id)
    return node_id


def get_nodes(structure):
    if isinstance(structure, dict):
        structure_node = copy.deepcopy(structure)
        structure_node.pop('nodes', None)
        nodes = [structure_node]
        for key in list(structure.keys()):
            if 'nodes' in key:
                nodes.extend(get_nodes(structure[key]))
        return nodes
    elif isinstance(structure, list):
        nodes = []
        for item in structure:
            nodes.extend(get_nodes(item))
        return nodes


def structure_to_list(structure):
    if isinstance(structure, dict):
        nodes = [structure]
        if 'nodes' in structure:
            nodes.extend(structure_to_list(structure['nodes']))
        return nodes
    elif isinstance(structure, list):
        nodes = []
        for item in structure:
            nodes.extend(structure_to_list(item))
        return nodes


def get_leaf_nodes(structure):
    if isinstance(structure, dict):
        if not structure.get('nodes'):
            structure_node = copy.deepcopy(structure)
            structure_node.pop('nodes', None)
            return [structure_node]
        leaf_nodes = []
        for key in list(structure.keys()):
            if 'nodes' in key:
                leaf_nodes.extend(get_leaf_nodes(structure[key]))
        return leaf_nodes
    elif isinstance(structure, list):
        leaf_nodes = []
        for item in structure:
            leaf_nodes.extend(get_leaf_nodes(item))
        return leaf_nodes


def is_leaf_node(data, node_id):
    def find_node(data, node_id):
        if isinstance(data, dict):
            if data.get('node_id') == node_id:
                return data
            for key in data.keys():
                if 'nodes' in key:
                    result = find_node(data[key], node_id)
                    if result:
                        return result
        elif isinstance(data, list):
            for item in data:
                result = find_node(item, node_id)
                if result:
                    return result
        return None

    node = find_node(data, node_id)
    return bool(node and not node.get('nodes'))


def get_last_node(structure):
    return structure[-1]


# ── PDF helpers (verbatim) ───────────────────────────────────────────────────

def extract_text_from_pdf(pdf_path):
    pdf_reader = PyPDF2.PdfReader(pdf_path)
    text = ""
    for page_num in range(len(pdf_reader.pages)):
        page = pdf_reader.pages[page_num]
        text += page.extract_text()
    return text


def get_pdf_title(pdf_path):
    pdf_reader = PyPDF2.PdfReader(pdf_path)
    meta = pdf_reader.metadata
    return meta.title if meta and meta.title else 'Untitled'


def get_text_of_pages(pdf_path, start_page, end_page, tag=True):
    pdf_reader = PyPDF2.PdfReader(pdf_path)
    text = ""
    for page_num in range(start_page - 1, end_page):
        page = pdf_reader.pages[page_num]
        page_text = page.extract_text()
        if tag:
            text += f"<start_index_{page_num+1}>\n{page_text}\n<end_index_{page_num+1}>\n"
        else:
            text += page_text
    return text


def get_first_start_page_from_text(text):
    start_page = -1
    m = re.search(r'<start_index_(\d+)>', text)
    if m:
        start_page = int(m.group(1))
    return start_page


def get_last_start_page_from_text(text):
    start_page = -1
    matches = list(re.finditer(r'<start_index_(\d+)>', text))
    if matches:
        start_page = int(matches[-1].group(1))
    return start_page


def sanitize_filename(filename, replacement='-'):
    return filename.replace('/', replacement)


def get_pdf_name(pdf_path):
    if isinstance(pdf_path, str):
        return os.path.basename(pdf_path)
    elif isinstance(pdf_path, BytesIO):
        pdf_reader = PyPDF2.PdfReader(pdf_path)
        meta = pdf_reader.metadata
        name = meta.title if meta and meta.title else 'Untitled'
        return sanitize_filename(name)


class JsonLogger:
    def __init__(self, file_path):
        pdf_name = get_pdf_name(file_path)
        current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filename = f"{pdf_name}_{current_time}.json"
        os.makedirs("./logs", exist_ok=True)
        self.log_data = []

    def log(self, level, message, **kwargs):
        if isinstance(message, dict):
            self.log_data.append(message)
        else:
            self.log_data.append({'message': message})
        with open(self._filepath(), "w") as f:
            json.dump(self.log_data, f, indent=2)

    def info(self, message, **kwargs):
        self.log("INFO", message, **kwargs)

    def error(self, message, **kwargs):
        self.log("ERROR", message, **kwargs)

    def debug(self, message, **kwargs):
        self.log("DEBUG", message, **kwargs)

    def exception(self, message, **kwargs):
        kwargs["exception"] = True
        self.log("ERROR", message, **kwargs)

    def _filepath(self):
        return os.path.join("logs", self.filename)


# ── List/tree transforms (verbatim) ──────────────────────────────────────────

def list_to_tree(data):
    def get_parent_structure(structure):
        if not structure:
            return None
        parts = str(structure).split('.')
        return '.'.join(parts[:-1]) if len(parts) > 1 else None

    nodes = {}
    root_nodes = []

    for item in data:
        structure = item.get('structure')
        node = {
            'title': item.get('title'),
            'start_index': item.get('start_index'),
            'end_index': item.get('end_index'),
            'nodes': [],
        }
        nodes[structure] = node
        parent_structure = get_parent_structure(structure)
        if parent_structure:
            if parent_structure in nodes:
                nodes[parent_structure]['nodes'].append(node)
            else:
                root_nodes.append(node)
        else:
            root_nodes.append(node)

    def clean_node(node):
        if not node['nodes']:
            del node['nodes']
        else:
            for child in node['nodes']:
                clean_node(child)
        return node

    return [clean_node(node) for node in root_nodes]


def add_preface_if_needed(data):
    if not isinstance(data, list) or not data:
        return data
    if data[0].get('physical_index') is not None and data[0]['physical_index'] > 1:
        preface_node = {
            "structure": "0",
            "title": "Preface",
            "physical_index": 1,
        }
        data.insert(0, preface_node)
    return data


def get_page_tokens(pdf_path, model=None, pdf_parser="PyPDF2"):
    if pdf_parser == "PyPDF2":
        pdf_reader = PyPDF2.PdfReader(pdf_path)
        page_list = []
        for page_num in range(len(pdf_reader.pages)):
            page = pdf_reader.pages[page_num]
            page_text = page.extract_text()
            token_length = count_tokens(page_text, model=model)
            page_list.append((page_text, token_length))
        return page_list
    elif pdf_parser == "PyMuPDF":
        if isinstance(pdf_path, BytesIO):
            doc = pymupdf.open(stream=pdf_path, filetype="pdf")
        elif isinstance(pdf_path, str) and os.path.isfile(pdf_path) and pdf_path.lower().endswith(".pdf"):
            doc = pymupdf.open(pdf_path)
        else:
            raise ValueError(f"Unsupported input: {pdf_path}")
        page_list = []
        for page in doc:
            page_text = page.get_text()
            token_length = count_tokens(page_text, model=model)
            page_list.append((page_text, token_length))
        return page_list
    else:
        raise ValueError(f"Unsupported PDF parser: {pdf_parser}")


def get_text_of_pdf_pages(pdf_pages, start_page, end_page):
    text = ""
    for page_num in range(start_page - 1, end_page):
        text += pdf_pages[page_num][0]
    return text


def get_text_of_pdf_pages_with_labels(pdf_pages, start_page, end_page):
    text = ""
    for page_num in range(start_page - 1, end_page):
        text += f"<physical_index_{page_num+1}>\n{pdf_pages[page_num][0]}\n<physical_index_{page_num+1}>\n"
    return text


def get_number_of_pages(pdf_path):
    pdf_reader = PyPDF2.PdfReader(pdf_path)
    return len(pdf_reader.pages)


def post_processing(structure, end_physical_index):
    for i, item in enumerate(structure):
        item['start_index'] = item.get('physical_index')
        if i < len(structure) - 1:
            if structure[i + 1].get('appear_start') == 'yes':
                item['end_index'] = structure[i + 1]['physical_index'] - 1
            else:
                item['end_index'] = structure[i + 1]['physical_index']
        else:
            item['end_index'] = end_physical_index
    tree = list_to_tree(structure)
    if tree:
        return tree
    for node in structure:
        node.pop('appear_start', None)
        node.pop('physical_index', None)
    return structure


def clean_structure_post(data):
    if isinstance(data, dict):
        data.pop('page_number', None)
        data.pop('start_index', None)
        data.pop('end_index', None)
        if 'nodes' in data:
            clean_structure_post(data['nodes'])
    elif isinstance(data, list):
        for section in data:
            clean_structure_post(section)
    return data


def remove_fields(data, fields=('text',)):
    if isinstance(data, dict):
        return {k: remove_fields(v, fields) for k, v in data.items() if k not in fields}
    elif isinstance(data, list):
        return [remove_fields(item, fields) for item in data]
    return data


def print_toc(tree, indent=0):
    for node in tree:
        print('  ' * indent + node.get('title', ''))
        if node.get('nodes'):
            print_toc(node['nodes'], indent + 1)


def remove_structure_text(data):
    if isinstance(data, dict):
        data.pop('text', None)
        if 'nodes' in data:
            remove_structure_text(data['nodes'])
    elif isinstance(data, list):
        for item in data:
            remove_structure_text(item)
    return data


def check_token_limit(structure, limit=110000):
    lst = structure_to_list(structure)
    for node in lst:
        num_tokens = count_tokens(node.get('text', ''), model=None)
        if num_tokens > limit:
            print(f"Node ID: {node.get('node_id')} has {num_tokens} tokens")
            print("Title:", node.get('title'))


def convert_physical_index_to_int(data):
    if isinstance(data, list):
        for i in range(len(data)):
            if isinstance(data[i], dict) and 'physical_index' in data[i]:
                if isinstance(data[i]['physical_index'], str):
                    if data[i]['physical_index'].startswith('<physical_index_'):
                        data[i]['physical_index'] = int(data[i]['physical_index'].split('_')[-1].rstrip('>').strip())
                    elif data[i]['physical_index'].startswith('physical_index_'):
                        data[i]['physical_index'] = int(data[i]['physical_index'].split('_')[-1].strip())
    elif isinstance(data, str):
        if data.startswith('<physical_index_'):
            data = int(data.split('_')[-1].rstrip('>').strip())
        elif data.startswith('physical_index_'):
            data = int(data.split('_')[-1].strip())
        if isinstance(data, int):
            return data
        return None
    return data


def convert_page_to_int(data):
    for item in data:
        if 'page' in item and isinstance(item['page'], str):
            try:
                item['page'] = int(item['page'])
            except ValueError:
                pass
    return data


def add_node_text(node, pdf_pages):
    if isinstance(node, dict):
        start_page = node.get('start_index')
        end_page = node.get('end_index')
        node['text'] = get_text_of_pdf_pages(pdf_pages, start_page, end_page)
        if 'nodes' in node:
            add_node_text(node['nodes'], pdf_pages)
    elif isinstance(node, list):
        for index in range(len(node)):
            add_node_text(node[index], pdf_pages)


def add_node_text_with_labels(node, pdf_pages):
    if isinstance(node, dict):
        start_page = node.get('start_index')
        end_page = node.get('end_index')
        node['text'] = get_text_of_pdf_pages_with_labels(pdf_pages, start_page, end_page)
        if 'nodes' in node:
            add_node_text_with_labels(node['nodes'], pdf_pages)
    elif isinstance(node, list):
        for index in range(len(node)):
            add_node_text_with_labels(node[index], pdf_pages)


async def generate_node_summary(node, model=None):
    prompt = f"""You are given a part of a document, your task is to generate a description of the partial document about what are main points covered in the partial document.

    Partial Document Text: {node['text']}

    Directly return the description, do not include any other text.
    """
    return await llm_acompletion(model, prompt)


async def generate_summaries_for_structure(structure, model=None):
    nodes = structure_to_list(structure)
    tasks = [generate_node_summary(node, model=model) for node in nodes]
    summaries = await asyncio.gather(*tasks)
    for node, summary in zip(nodes, summaries):
        node['summary'] = summary
    return structure


def create_clean_structure_for_description(structure):
    if isinstance(structure, dict):
        clean_node = {}
        for key in ['title', 'node_id', 'summary', 'prefix_summary']:
            if key in structure:
                clean_node[key] = structure[key]
        if 'nodes' in structure and structure['nodes']:
            clean_node['nodes'] = create_clean_structure_for_description(structure['nodes'])
        return clean_node
    elif isinstance(structure, list):
        return [create_clean_structure_for_description(item) for item in structure]
    return structure


def generate_doc_description(structure, model=None):
    prompt = f"""Your are an expert in generating descriptions for a document.
    You are given a structure of a document. Your task is to generate a one-sentence description for the document, which makes it easy to distinguish the document from other documents.

    Document Structure: {structure}

    Directly return the description, do not include any other text.
    """
    return llm_completion(model, prompt)


def reorder_dict(data, key_order):
    if not key_order:
        return data
    return {key: data[key] for key in key_order if key in data}


def format_structure(structure, order=None):
    if not order:
        return structure
    if isinstance(structure, dict):
        if 'nodes' in structure:
            structure['nodes'] = format_structure(structure['nodes'], order)
        if not structure.get('nodes'):
            structure.pop('nodes', None)
        structure = reorder_dict(structure, order)
    elif isinstance(structure, list):
        structure = [format_structure(item, order) for item in structure]
    return structure


class ConfigLoader:
    def __init__(self, default_path: str | None = None):
        if default_path is None:
            default_path = Path(__file__).parent / "config.yaml"
        self._default_dict = self._load_yaml(default_path)

    @staticmethod
    def _load_yaml(path):
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def _validate_keys(self, user_dict):
        unknown_keys = set(user_dict) - set(self._default_dict)
        if unknown_keys:
            raise ValueError(f"Unknown config keys: {unknown_keys}")

    def load(self, user_opt=None):
        if user_opt is None:
            user_dict = {}
        elif isinstance(user_opt, config):
            user_dict = vars(user_opt)
        elif isinstance(user_opt, dict):
            user_dict = user_opt
        else:
            raise TypeError("user_opt must be dict, config(SimpleNamespace) or None")

        self._validate_keys(user_dict)
        merged = {**self._default_dict, **user_dict}
        return config(**merged)


def create_node_mapping(tree):
    mapping = {}

    def _traverse(nodes):
        for node in nodes:
            if node.get('node_id'):
                mapping[node['node_id']] = node
            if node.get('nodes'):
                _traverse(node['nodes'])
    _traverse(tree)
    return mapping


def print_tree(tree, indent=0):
    for node in tree:
        summary = node.get('summary') or node.get('prefix_summary', '')
        summary_str = f"  —  {summary[:60]}..." if summary else ""
        print('  ' * indent + f"[{node.get('node_id', '?')}] {node.get('title', '')}{summary_str}")
        if node.get('nodes'):
            print_tree(node['nodes'], indent + 1)


def print_wrapped(text, width=100):
    for line in text.splitlines():
        print(textwrap.fill(line, width=width))
