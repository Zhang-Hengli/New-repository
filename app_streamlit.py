"""
Carbon Footprint Factor Selector - Streamlit Version
碳足迹因子智能选择器
"""
import os
import sys
import time
import logging

# 配置日志 - 只输出我们需要的，不输出Streamlit的访问日志
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s',  # 简化格式
    datefmt='%H:%M:%S',
    stream=sys.stdout
)

# 禁用Streamlit的详细日志
logging.getLogger("werkzeug").setLevel(logging.WARNING)
logging.getLogger("streamlit").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)

# 使用 Hugging Face 中国镜像
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import streamlit as st
import chromadb
from openai import OpenAI
from sentence_transformers import SentenceTransformer
import numpy as np
import re
import random
import traceback
import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

# ============ 配置 ============
CHROMA_PATH = "./chroma_db"
EMBEDDING_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
TOP_K = 150
MIN_RESULTS = 6
MAX_RESULTS = 30

DEEPSEEK_API_KEY = "sk-047bd10a8be74a42a60f881fe3a55e9a"
DEEPSEEK_MODEL = "deepseek-v4-flash"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"

deepseek_client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)

GEOGRAPHIES = [
    "Austria (AT)", "Canada, Quebec (CA-QC)", "Europe without Switzerland and Austria",
    "India (IN)", "Rest-of-World (RoW)", "Switzerland (CH)", "Germany (DE)",
    "USA", "China (CN)", "Japan (JP)", "Brazil (BR)", "Australia (AU)",
    "France (FR)", "United Kingdom (GB)", "GLO"
]

TIME_RANGES = [
    "2012-2025", "2015-2022", "2018-2023", "2020-2025", "2010-2020",
    "2015-2020", "2018-2022", "2021-2026", "2019-2024"
]

collection = None
model = None

@st.cache_resource
def init_models():
    global collection, model
    logger.info("="*50)
    logger.info("🚀 启动碳足迹因子智能选择器")
    logger.info("="*50)
    logger.info("📦 正在加载向量数据库...")
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = chroma_client.get_collection("ecoinvent")
    logger.info(f"✅ 向量数据库加载完成，共 {collection.count()} 条记录")
    
    logger.info("🤖 正在加载Embedding模型...")
    model = SentenceTransformer(EMBEDDING_MODEL)
    logger.info(f"✅ Embedding模型加载完成: {EMBEDDING_MODEL}")
    logger.info("="*50)
    logger.info("✨ 系统初始化完成，可以开始检索！")
    logger.info("="*50)
    return collection, model


def extract_keywords(text):
    if not text:
        return []
    prompt = f"""用户输入了一段生产工艺描述：
"{text}"

请提取其中最核心的关键词（2-4个），用于在LCA数据库中检索生产工艺。

要求：
1. 只提取名词性关键词（如：热裂解、流化床、蒸馏）
2. 忽略修饰词（如：利用、进行、这个、一种）
3. 最多4个关键词
4. 输出格式：每行一个关键词，不要解释"""
    try:
        response = deepseek_client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3
        )
        keywords = response.choices[0].message.content.strip().split('\n')
        return [k.strip() for k in keywords if k.strip()]
    except:
        return [text]

def expand_keywords(text):
    if not text:
        return []
    prompt = f"""用户输入：{text}

请按以下步骤处理：
1. 将用户输入翻译成英文（这作为"完全一致"项）
2. 额外提供4个相关英文同义词或相关术语

关联性定义：
- 完全一致：英文翻译，与原意等价
- 极高：非常接近的英文替代词
- 高：相关性强的英文相关词
- 一般：有一定关联但可能产生噪音的英文词
- 低：关联性较弱的英文词

【关键要求】
- 禁止输出任何中文字符！
- 只输出英文关键词！
- 第一个必须是英文翻译（标记为"完全一致"）
- 后续4个是英文同义词（从"极高"、"高"、"一般"、"低"中选择标注）

输出格式（严格按此格式，每行一个）：
关键词|关联性

例如输入"pp塑料"：
PP plastic|完全一致
polypropylene|极高
polypropylene resin|极高
thermosetting plastic|高
industrial polymer|一般

最多5个，全部必须是英文！"""
    try:
        response = deepseek_client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3
        )
        result = response.choices[0].message.content.strip()
        keywords_with_level = []
        for line in result.split('\n'):
            line = line.strip()
            if '|' in line:
                parts = line.split('|')
                if len(parts) == 2:
                    keyword = parts[0].strip()
                    level = parts[1].strip()
                    if keyword and level in ["完全一致", "极高", "高", "一般", "低"]:
                        if re.search(r'[a-zA-Z]', keyword) and not contains_chinese(keyword):
                            keywords_with_level.append((keyword, level))
        return keywords_with_level[:5]
    except Exception as e:
        return []

def contains_chinese(text):
    return bool(re.search(r'[\u4e00-\u9fff]', text))

def is_info_less_activity(product_name, activity_name):
    p = product_name.strip().lower()
    a = activity_name.strip().lower()
    if a == p:
        return True
    if ',' in p:
        before = p[:p.index(',')].strip()
        after = p[p.index(',')+1:].strip()
        for sep in [', ', ',']:
            if a == before + ' production' + sep + after:
                return True
            if a == before + ' construction' + sep + after:
                return True
    if a == p + ' production' or a == p + ' construction':
        return True
    if a == 'market for ' + p:
        return True
    if a == 'market group for ' + p:
        return True
    return False

LEVEL_WEIGHTS = {"完全一致": 0.9, "极高": 0.7, "高": 0.3}
DEPRECATED_LEVELS = ["一般", "低"]

def calculate_retrieval_quota(keywords_with_level, has_original=True, mode="weight", fixed_quota=80):
    if not keywords_with_level:
        return []
    valid_keywords = [(kw, level) for kw, level in keywords_with_level if level not in DEPRECATED_LEVELS]
    is_fallback = False
    if not valid_keywords:
        is_fallback = True
        any_general = [(kw, level) for kw, level in keywords_with_level if level == "一般"]
        any_low = [(kw, level) for kw, level in keywords_with_level if level == "低"]
        if any_general:
            valid_keywords = any_general
        elif any_low:
            valid_keywords = any_low
    results = []
    total_quota = fixed_quota if mode == "fixed" else 80
    if has_original and not is_fallback:
        quota = round(total_quota * 0.2) if mode == "fixed" else round(total_quota / (sum(LEVEL_WEIGHTS.get(level, 0.3) for _, level in valid_keywords) + 1.0))
        results.append((None, quota))
    if is_fallback:
        count = len(valid_keywords)
        quota = round(total_quota / count)
        for keyword, level in valid_keywords:
            results.append((keyword, quota))
    else:
        if mode == "fixed":
            remaining_quota = total_quota - sum(q for _, q in results)
            count = len(valid_keywords)
            if count > 0:
                quota = round(remaining_quota / count)
                for keyword, level in valid_keywords:
                    results.append((keyword, quota))
        else:
            total_weight = sum(LEVEL_WEIGHTS.get(level, 0.3) for _, level in valid_keywords)
            if has_original:
                total_weight += 1.0
            for keyword, level in valid_keywords:
                weight = LEVEL_WEIGHTS.get(level, 0.3)
                quota = round(total_quota * weight / total_weight)
                results.append((keyword, quota))
    return results

def expand_process_keywords(process_text):
    if not process_text:
        return []
    keywords = extract_keywords(process_text)
    expanded = []
    for kw in keywords:
        exp = expand_keywords(kw)
        expanded.extend(exp)
    seen = {}
    for keyword, level in expanded:
        if keyword not in seen:
            seen[keyword] = level
    return list(seen.items())

def judge_waste(judge_text):
    if not judge_text:
        return None
    prompt = f"""判断以下描述是否涉及废弃物处理：
"{judge_text}"
只输出：是 或 否"""
    try:
        response = deepseek_client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1
        )
        result = response.choices[0].message.content.strip()
        return True if "是" in result else False if "否" in result else None
    except:
        return None

def judge_infrastructure(product_name):
    if not product_name:
        return None
    prompt = f"""判断以下产品名称是否属于"设施/设备"类型：
{product_name}
设施：工厂、发电厂、建筑物、机械设备、交通工具等
不是设施：工业原材料、化学品、零部件等
只输出：是 或 否"""
    try:
        response = deepseek_client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1
        )
        result = response.choices[0].message.content.strip()
        return True if "是" in result else False if "否" in result else None
    except:
        return None

def llm_evaluate_candidates(user_input, docs, metadatas):
    if not docs:
        return {}
    GROUP_SIZE = 25
    candidates = []
    total_count = len(docs)
    for i, meta in enumerate(metadatas):
        product_name = meta.get('product_name', 'N/A')
        activity_name = meta.get('activity_name', 'N/A')
        if is_info_less_activity(product_name, activity_name):
            activity_display = ""
        else:
            activity_display = activity_name
        candidates.append({
            'idx': i,
            'product_name': product_name,
            'activity_display': activity_display
        })
    groups = [candidates[i:i+GROUP_SIZE] for i in range(0, len(candidates), GROUP_SIZE)]
    
    def call_llm(group, group_id):
        context_lines = []
        for j, c in enumerate(group):
            context_lines.append(f"【候选{j+1}】\n产品名称: {c['product_name']}\n活动名称: {c['activity_display']}")
        context = "\n\n".join(context_lines)
        group_size = len(group)
        prompt = f"""用户需求：{user_input}

候选因子清单（第{group_id+1}组）：
{context}

请根据用户需求，对上述每个候选因子打分（0-100分），并给出简要理由。

【重要规则】
1. 必须输出{group_size}个评分，一个都不能少！
2. 理由要简洁，不超过20个字
3. 每个评分单独一行，按候选序号排列
4. 如果某候选因子的"活动名称"为空，则表示该因子代表的是市场平均值或不指向特定工艺的值，打分时应侧重于产品名称匹配度
5. 请独立评分，不受当前组内其他候选因子的影响
6. 【再生材料/绿色属性匹配规则】
  - 首先判断用户需求中是否明确标注或暗示了以下任何一项：
    * 是再生材料（如：再生、回收、recycled）
    * 来自于生物质即原材料是生物质（如：生物质、biomass、bio-based）
    * 使用了绿色能源（如：绿色能源、renewable、solar、wind、hydroelectric、清洁能源）
  - 如果用户需求中上述三项都没有明确标注或暗示，则：
    * 对于候选因子中明确标注或暗示了上述绿色属性的，应在原有评分基础上减3分
7. 评分时，产品名的匹配比工艺的匹配重要，应优先确保产品名称的匹配度

输出格式（严格按此格式）：
1: 85 理由：产品名称高度匹配
2: 72 理由：工艺相关但材质有差异
...
{group_size}: 40 理由：相关性较低"""
        try:
            response = deepseek_client.chat.completions.create(
                model=DEEPSEEK_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3
            )
            result = response.choices[0].message.content.strip()
            scores = {}
            for j in range(group_size):
                match = re.search(rf'^{j+1}:\s*(\d+)\s*理由[：:]\s*(.+?)(?=\n\d+:|$)', result, re.MULTILINE | re.DOTALL)
                if match:
                    scores[j] = {'score': int(match.group(1)), 'reason': match.group(2).strip()[:50]}
                else:
                    match_simple = re.search(rf'^{j+1}:\s*(\d+)', result, re.MULTILINE)
                    if match_simple:
                        scores[j] = {'score': int(match_simple.group(1)), 'reason': '（无理由）'}
                    else:
                        scores[j] = {'score': 50, 'reason': '（解析失败，默认50分）'}
            return scores, group
        except Exception as e:
            return {j: {'score': 50, 'reason': '（异常，默认50分）'} for j in range(len(group))}, group
    
    all_scores = {}
    total_groups = len(groups)
    logger.info(f"   共分为 {total_groups} 组，每组 25 条")
    
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = {executor.submit(call_llm, g, gi): gi for gi, g in enumerate(groups)}
        for future in as_completed(futures):
            gi = futures[future]
            scores, group = future.result()
            logger.info(f"   ✅ 第 {gi+1}/{total_groups} 组处理完成")
            for local_idx, score_data in scores.items():
                global_idx = group[local_idx]['idx']
                all_scores[global_idx] = score_data
    return all_scores

def calculate_final_score(llm_score, user_input_is_waste, cut_off_classification, user_is_infra, candidate_is_infra, is_factor_a, user_has_process):
    score = llm_score
    deductions = []
    cut_off_lower = cut_off_classification.lower()
    db_is_product = cut_off_lower == "allocatable product"
    db_is_waste = cut_off_lower == "waste"
    db_is_recyclable = cut_off_lower == "recyclable"
    if user_input_is_waste is not None:
        if user_input_is_waste and db_is_product:
            score -= 25
            deductions.append({"规则": "规则1-废弃物", "判断": f"用户废弃物={user_input_is_waste}, 数据库={cut_off_lower}", "扣分": -25})
        elif not user_input_is_waste and (db_is_waste or db_is_recyclable):
            score -= 25
            deductions.append({"规则": "规则1-废弃物", "判断": f"用户废弃物={user_input_is_waste}, 数据库={cut_off_lower}", "扣分": -25})
    if not user_has_process and not is_factor_a:
        score -= 5
        deductions.append({"规则": "规则2-低信息量activity", "判断": "用户未填工艺+非因子A", "扣分": -5})
    if candidate_is_infra and user_is_infra == False:
        score -= 10
        deductions.append({"规则": "规则3-设施设备", "判断": "用户设施=否, 候选设施=是", "扣分": -10})
    score = max(0, score)
    return score, deductions

def generate_random_geographies():
    num_geos = random.randint(2, 5)
    row_geo = "Rest-of-World (RoW)"
    geos = [row_geo]
    available = [g for g in GEOGRAPHIES if g != row_geo]
    geos.extend(random.sample(available, min(num_geos - 1, len(available))))
    return geos


def search_and_recommend(cas_number, product_name, process, remark):
    if not product_name.strip():
        return None, "请输入产品名称开始匹配"
    
    # 计时器
    start_time = time.time()
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    def update_progress(pct, msg):
        elapsed = time.time() - start_time
        progress_bar.progress(pct)
        status_text.text(f"{msg} ({elapsed:.1f}s)")
    
    # ========== CMD日志输出 ==========
    logger.info("")
    logger.info("━"*50)
    logger.info("🔍 开始新的检索任务")
    logger.info("━"*50)
    logger.info(f"📝 输入信息:")
    logger.info(f"   CAS号: {cas_number if cas_number else '未填写'}")
    logger.info(f"   产品名: {product_name}")
    logger.info(f"   工艺: {process if process else '未填写'}")
    logger.info(f"   备注: {remark if remark else '未填写'}")
    logger.info("")
    
    update_progress(0.05, "AI扩展同义词...")
    product_keywords = []
    process_keywords = []
    
    if product_name:
        logger.info("🔄 正在通过DeepSeek扩展产品关键词...")
        product_keywords = expand_keywords(product_name.strip())
        if product_keywords:
            kw_display = ", ".join([f"{kw}({lv})" for kw, lv in product_keywords[:5]])
            logger.info(f"✅ 产品关键词扩展完成: {kw_display}")
        else:
            logger.warning("⚠️ 产品关键词扩展失败，使用原始输入")
    
    if process:
        logger.info("🔄 正在通过DeepSeek扩展工艺关键词...")
        process_keywords = expand_process_keywords(process.strip())
        if process_keywords:
            kw_display = ", ".join([f"{kw}({lv})" for kw, lv in process_keywords[:5]])
            logger.info(f"✅ 工艺关键词扩展完成: {kw_display}")
        else:
            logger.warning("⚠️ 工艺关键词扩展失败")
    else:
        logger.info("📌 未填写工艺，跳过工艺关键词扩展")
    
    update_progress(0.1, "向量检索中...")
    logger.info("")
    logger.info("📊 开始向量检索...")
    logger.info(f"   候选集大小目标: 100条")
    has_chinese = contains_chinese(product_name)
    product_quota = calculate_retrieval_quota(product_keywords, has_original=not has_chinese, mode="fixed", fixed_quota=120)
    
    all_docs = []
    all_metadatas = []
    all_distances = []
    all_sources = []
    seen_ids = set()
    cas_matched_ids = set()
    
    # CAS精确匹配
    cas_match_count = 0
    if cas_number:
        cas_clean = cas_number.replace(" ", "").replace("-", "").strip()
        if cas_clean:
            logger.info(f"🔍 正在通过CAS号精确匹配: {cas_clean}")
            all_data = collection.get()
            for i, meta in enumerate(all_data['metadatas']):
                db_cas = (meta.get('cas_number', '') or '').replace(" ", "").replace("-", "").strip()
                if db_cas == cas_clean:
                    doc_id = meta.get('activity_name', '') + meta.get('product_name', '')
                    if doc_id not in seen_ids:
                        seen_ids.add(doc_id)
                        all_docs.append(all_data['documents'][i])
                        all_metadatas.append(meta)
                        all_distances.append(0.0)
                        all_sources.append(f"CAS精确:{cas_number.strip()}")
                        cas_matched_ids.add(doc_id)
                        cas_match_count += 1
                        if len(all_docs) >= 30:
                            break
            logger.info(f"✅ CAS精确匹配: 找到 {cas_match_count} 条记录")
    
    # 产品关键词检索
    logger.info("🔍 正在通过产品关键词检索...")
    for keyword, quota in product_quota:
        if keyword is None:
            source_name = f"原始输入:{product_name.strip()}"
            query_emb = model.encode([product_name.strip()])
            search_term = product_name.strip()
        else:
            source_name = f"同义词:{keyword}"
            query_emb = model.encode([keyword])
            search_term = keyword
        results = collection.query(query_embeddings=query_emb.tolist(), n_results=quota)
        added = 0
        for doc, meta, dist in zip(results['documents'][0], results['metadatas'][0], results.get('distances', [[]])[0]):
            doc_id = meta.get('activity_name', '') + meta.get('product_name', '')
            if doc_id not in seen_ids:
                seen_ids.add(doc_id)
                all_docs.append(doc)
                all_metadatas.append(meta)
                all_distances.append(dist)
                all_sources.append(source_name)
                added += 1
        logger.info(f"   [{search_term}] 检索到 {len(results['documents'][0])} 条，新增 {added} 条 (配额:{quota})")
    
    logger.info(f"📦 产品关键词检索完成，当前候选集: {len(all_docs)} 条")
    
    # 工艺关键词检索
    if process_keywords:
        logger.info("🔍 正在通过工艺关键词检索...")
        process_quota = calculate_retrieval_quota(process_keywords, has_original=not contains_chinese(process), mode="fixed", fixed_quota=45)
        for keyword, quota in process_quota:
            if keyword is None:
                source_name = f"原始工艺:{process.strip()}"
                query_emb = model.encode([process.strip()])
                search_term = process.strip()
            else:
                source_name = f"工艺同义词:{keyword}"
                query_emb = model.encode([keyword])
                search_term = keyword
            results = collection.query(query_embeddings=query_emb.tolist(), n_results=quota)
            added = 0
            for doc, meta, dist in zip(results['documents'][0], results['metadatas'][0], results.get('distances', [[]])[0]):
                doc_id = meta.get('activity_name', '') + meta.get('product_name', '')
                if doc_id not in seen_ids:
                    seen_ids.add(doc_id)
                    all_docs.append(doc)
                    all_metadatas.append(meta)
                    all_distances.append(dist)
                    all_sources.append(source_name)
                    added += 1
            logger.info(f"   [{search_term}] 检索到 {len(results['documents'][0])} 条，新增 {added} 条")
        
        logger.info(f"📦 工艺关键词检索完成，当前候选集: {len(all_docs)} 条")
    
    # market for补充
    if not process or not process.strip():
        logger.info("🔍 正在补充Market for检索...")
        for keyword, quota in product_quota:
            search_term = product_name.strip() if keyword is None else keyword
            market_query = f"market for {search_term}"
            try:
                query_emb = model.encode([market_query])
                results = collection.query(query_embeddings=query_emb.tolist(), n_results=15)
                added = 0
                for doc, meta, dist in zip(results['documents'][0], results['metadatas'][0], results.get('distances', [[]])[0]):
                    doc_id = meta.get('activity_name', '') + meta.get('product_name', '')
                    if doc_id not in seen_ids:
                        seen_ids.add(doc_id)
                        all_docs.append(doc)
                        all_metadatas.append(meta)
                        all_distances.append(dist)
                        all_sources.append(f"Market补充:{search_term}")
                        added += 1
                if added > 0:
                    logger.info(f"   [Market for {search_term}] 新增 {added} 条")
            except:
                pass
    
    MIN_CANDIDATES = 100
    if len(all_docs) < MIN_CANDIDATES:
        logger.info(f"📦 候选集不足100条({len(all_docs)}条)，进行扩展检索...")
        extra_keywords = ["energy", "power generation", "energy supply", "electricity generation", "power plant", "energy system", "utility", "power system", "electric grid", "energy distribution"]
        for keyword in extra_keywords:
            if len(all_docs) >= MIN_CANDIDATES:
                break
            extra_results = collection.query(query_embeddings=model.encode([keyword]).tolist(), n_results=30)
            added = 0
            for doc, meta, dist in zip(extra_results['documents'][0], extra_results['metadatas'][0], extra_results.get('distances', [[]])[0]):
                if len(all_docs) >= MIN_CANDIDATES:
                    break
                doc_id = meta.get('activity_name', '') + meta.get('product_name', '')
                if doc_id not in seen_ids:
                    seen_ids.add(doc_id)
                    all_docs.append(doc)
                    all_metadatas.append(meta)
                    all_distances.append(dist)
                    all_sources.append(f"扩展检索:{keyword}")
                    added += 1
            if added > 0:
                logger.info(f"   [扩展:{keyword}] 新增 {added} 条")
    
    logger.info(f"✅ 向量检索完成，共获取 {len(all_docs)} 条候选记录")
    
    docs = all_docs[:MIN_CANDIDATES]
    metadatas = all_metadatas[:MIN_CANDIDATES]
    distances = all_distances[:MIN_CANDIDATES]
    sources = all_sources[:MIN_CANDIDATES]
    
    # 输出所有候选因子详情
    logger.info("")
    logger.info("📋 候选因子列表:")
    logger.info("━" * 100)
    logger.info(f"{'序号':^6}|{'Product Name':^45}|{'Activity Name':^35}|{'来源':^15}")
    logger.info("━" * 100)
    for idx, (meta, src) in enumerate(zip(metadatas, sources), 1):
        product = meta.get('product_name', 'N/A')[:43]
        activity = meta.get('activity_name', 'N/A')[:33]
        src_short = src[:13]
        logger.info(f"{idx:^6}|{product:<45}|{activity:<35}|{src_short:^15}")
    logger.info("━" * 100)
    
    cas_matched_ids_topk = set()
    for meta in metadatas:
        doc_id = meta.get('activity_name', '') + meta.get('product_name', '')
        if doc_id in cas_matched_ids:
            cas_matched_ids_topk.add(doc_id)
    
    update_progress(0.3, "AI预判断中...")
    logger.info("")
    logger.info("🤖 正在进行AI预判断...")
    judge_text = " ".join([p for p in [product_name, process, remark] if p])
    user_is_waste = judge_waste(judge_text)
    user_is_infra = judge_infrastructure(product_name)
    
    waste_str = "是" if user_is_waste == True else ("否" if user_is_waste == False else "不确定")
    infra_str = "是" if user_is_infra == True else ("否" if user_is_infra == False else "不确定")
    logger.info(f"   废弃物判断: {waste_str}")
    logger.info(f"   设施/设备判断: {infra_str}")
    
    update_progress(0.4, "LLM全量分析中...")
    logger.info("")
    logger.info("📊 正在进行LLM批量评分分析...")
    logger.info(f"   待分析候选数量: {len(docs)} 条")
    logger.info("   ⏳ LLM分析进行中，请稍候...")
    user_full_input = f"产品: {product_name}\n工艺: {process}\n备注: {remark}"
    llm_scores = llm_evaluate_candidates(user_full_input, docs, metadatas)
    logger.info("✅ LLM批量评分分析完成")
    
    update_progress(0.7, "计算最终分数...")
    logger.info("📐 正在计算最终分数并应用规则...")
    scored_results = []
    user_has_process = bool(process and process.strip())
    
    for i, (doc, meta) in enumerate(zip(docs, metadatas)):
        cut_off = meta.get('cut_off', '')
        candidate_sector = meta.get('sector', '')
        candidate_is_infra = "infrastructure" in candidate_sector.lower() and "machinery" in candidate_sector.lower()
        doc_id = meta.get('activity_name', '') + meta.get('product_name', '')
        is_cas_matched = doc_id in cas_matched_ids_topk
        candidate_product = meta.get('product_name', '')
        candidate_activity = meta.get('activity_name', '')
        is_factor_a = is_info_less_activity(candidate_product, candidate_activity)
        score_data = llm_scores.get(i, {'score': 50, 'reason': ''})
        llm_base_score = score_data['score']
        llm_reason = score_data['reason']
        if is_cas_matched and llm_base_score < 85:
            llm_base_score = 85
            llm_reason = "CAS精确匹配保底85分"
        final_score, deductions = calculate_final_score(llm_base_score, user_is_waste, cut_off, user_is_infra, candidate_is_infra, is_factor_a, user_has_process)
        scored_results.append({
            'meta': meta,
            'score': final_score,
            'llm_score': llm_base_score,
            'llm_reason': llm_reason,
            'deductions': deductions,
            'is_waste': cut_off.lower() in ["waste", "recyclable"],
            'is_cas_matched': is_cas_matched,
            'geographies': generate_random_geographies(),
            'time_period': random.choice(TIME_RANGES)
        })
    
    scored_results.sort(key=lambda x: (-x['score'], x.get('distance', 0)))
    filtered_results = [r for r in scored_results if r['score'] >= 60]
    top_results = filtered_results[:MAX_RESULTS] if len(filtered_results) >= MIN_RESULTS else scored_results[:MIN_RESULTS]
    
    # 输出完整LLM打分结果
    logger.info("")
    logger.info("📊 完整LLM打分结果:")
    logger.info("━" * 120)
    logger.info(f"{'#':^4}|{'Product Name':^40}|{'LLM分':^8}|{'理由':^25}|{'终分':^6}|{'扣分规则':^30}")
    logger.info("━" * 120)
    for i, r in enumerate(scored_results, 1):
        product = r['meta'].get('product_name', 'N/A')[:38]
        llm_score = r['llm_score']
        reason = r['llm_reason'][:23] if r['llm_reason'] else '无'
        final_score = r['score']
        deduct = ', '.join([d['规则'] + str(d['扣分']) for d in r['deductions']]) if r['deductions'] else '无'
        deduct_short = deduct[:28] if deduct else '无'
        cas_tag = '★' if r.get('is_cas_matched') else ''
        logger.info(f"{i:^4}|{product:<40}|{llm_score:^8}|{reason:<25}|{final_score:^6}{cas_tag}|{deduct_short:<30}")
    logger.info("━" * 120)
    
    # 输出统计信息
    logger.info("")
    logger.info("📈 检索结果统计:")
    logger.info(f"   总候选数: {len(scored_results)} 条")
    logger.info(f"   ≥60分(通过筛选): {len(filtered_results)} 条")
    logger.info(f"   ≥90分(高分推荐): {sum(1 for r in scored_results if r['score'] >= 90)} 条")
    logger.info(f"   80-89分(良好): {sum(1 for r in scored_results if 80 <= r['score'] < 90)} 条")
    logger.info(f"   60-79分(一般): {sum(1 for r in scored_results if 60 <= r['score'] < 80)} 条")
    logger.info(f"   最终输出: {len(top_results)} 条")
    logger.info(f"   CAS精确匹配: {sum(1 for r in top_results if r.get('is_cas_matched'))} 条")
    logger.info(f"   废弃物类型: {sum(1 for r in top_results if r.get('is_waste'))} 条")
    
    total_time = time.time() - start_time
    update_progress(1.0, f"完成！总用时: {total_time:.1f}秒")
    logger.info("")
    logger.info("━"*50)
    logger.info(f"✅ 检索任务完成！总用时: {total_time:.1f}秒")
    logger.info("━"*50)
    
    # 格式化关键词
    product_kw_str = ", ".join([f"{kw}({lv})" for kw, lv in product_keywords[:5]]) if product_keywords else "无"
    process_kw_str = ", ".join([f"{kw}({lv})" for kw, lv in process_keywords]) if process_keywords else "无"
    
    return top_results, {
        'user_is_waste': user_is_waste,
        'user_is_infra': user_is_infra,
        'product_kw_str': product_kw_str,
        'process_kw_str': process_kw_str,
        'total_time': total_time
    }


# ============ Streamlit UI ============
st.set_page_config(
    page_title="Carbon Footprint Factor Selector",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 自定义CSS
st.markdown("""
<style>
    /* 全局样式 */
    .stApp {
        background: linear-gradient(135deg, #F5F5F5 0%, #f8fafc 100%);
    }
    
    /* 缩小顶部空白 - 强制覆盖 */
    section.main {
        padding-top: 0.5rem !important;
        padding-bottom: 0.5rem !important;
    }
    div.block-container {
        padding-top: 0.5rem !important;
        padding-bottom: 0.5rem !important;
    }
    
    /* 左侧面板 - 悬浮固定 */
    .left-panel {
        position: sticky;
        top: 5px;
        max-height: calc(100vh - 10px);
        overflow-y: auto;
    }
    
    /* 左侧列容器 */
    [data-testid="stHorizontalBlock"]:first-child > div:first-child {
        position: sticky;
        top: 5px;
        align-self: flex-start;
    }
    
    /* 标题卡片 - 白色背景 */
    .header-card {
        background: white;
        border-radius: 12px;
        border: 2px solid #2EA266;
        box-shadow: 0 4px 12px rgba(46, 162, 102, 0.2);
        padding: 10px 16px;
        margin-bottom: 8px;
    }
    .header-card h1 {
        font-size: 16px;
        font-weight: 700;
        color: #2EA266;
        margin: 0 0 2px 0;
    }
    .header-card p {
        font-size: 11px;
        color: #2EA266;
        margin: 0;
    }
    
    /* 表单卡片 - 白色背景 */
    .form-card {
        background: white;
        border-radius: 12px;
        border: 2px solid #2EA266;
        box-shadow: 0 4px 12px rgba(46, 162, 102, 0.2);
        overflow: hidden;
    }
    
    /* 查询条件标签 */
    .query-label {
        padding: 8px 16px;
        border-bottom: 1px solid #E0E0E0;
        font-size: 13px;
        font-weight: 600;
        color: #2EA266;
    }
    
    /* 表单区域 */
    .form-area {
        padding: 12px 16px;
    }
    
    /* 输入框样式 - 白色背景 */
    .form-area div[data-testid="stTextInput"] > div > div > input,
    .form-area div[data-testid="stTextArea"] > div > div > textarea {
        background-color: white !important;
        border: 1px solid #D0D0D0 !important;
        border-radius: 6px;
    }
    .form-area div[data-testid="stTextInput"] > div > div > input:focus,
    .form-area div[data-testid="stTextArea"] > div > div > textarea:focus {
        border-color: #2EA266 !important;
        box-shadow: 0 0 0 2px rgba(46, 162, 102, 0.2) !important;
    }
    
    /* 增大输入框间距 */
    .form-area div[data-testid="stTextInput"],
    .form-area div[data-testid="stTextArea"] {
        margin-bottom: 12px !important;
    }
    
    /* Search按钮样式 - 绿色背景 */
    div[data-testid="stFormSubmitButton"] button,
    .form-area div[data-testid="stFormSubmitButton"] button,
    div.stButton > button {
        background-color: #2EA266 !important;
        color: white !important;
        border: none !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
    }
    div[data-testid="stFormSubmitButton"] button:hover,
    .form-area div[data-testid="stFormSubmitButton"] button:hover,
    div.stButton > button:hover {
        background-color: #248c4d !important;
    }
    
    /* 提示区 */
    .hint-box {
        padding: 8px 16px;
        background: #F5F5F5;
    }
    .hint-box p {
        font-size: 12px;
        color: #2EA266;
        line-height: 1.4;
        padding: 8px 12px;
        background: white;
        border: 1px solid #2EA266;
        border-radius: 6px;
        margin: 0;
    }
    
    /* 结果卡片 */
    .result-card {
        background: white;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        border-left: 5px solid #2EA266;
        padding: 20px 24px;
        margin-bottom: 16px;
        transition: all 0.2s;
    }
    .result-card:hover {
        box-shadow: 0 6px 16px rgba(0,0,0,0.12);
    }
    
    /* 分数圆圈 */
    .score-circle {
        width: 56px;
        height: 56px;
        border-radius: 50%;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        font-weight: 700;
    }
    .score-high { background: #E0E0E0; border: 3px solid #2EA266; color: #2EA266; }
    .score-medium { background: #FFF9C4; border: 3px solid #F9A825; color: #F57F17; }
    .score-low { background: #FFCDD2; border: 3px solid #D32F2F; color: #B71C1C; }
    
    /* 统计卡片 */
    .stat-card {
        background: white;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        border-left: 4px solid #2EA266;
        text-align: center;
    }
    .stat-num {
        font-size: 32px;
        font-weight: 700;
        color: #0f172a;
    }
    .stat-label {
        font-size: 13px;
        color: #64748b;
        margin-top: 4px;
    }
    
    /* 关键词标签 */
    .kw-tag {
        display: inline-block;
        padding: 4px 10px;
        background: #F5F5F5;
        border: 1px solid #D0D0D0;
        border-radius: 4px;
        font-size: 12px;
        color: #2EA266;
        margin-right: 8px;
        margin-bottom: 8px;
    }
    
    /* 地理位置 */
    .geo-tag {
        display: inline-block;
        padding: 3px 8px;
        background: white;
        border: 1px solid #e2e8f0;
        border-radius: 4px;
        font-size: 11px;
        color: #475569;
        margin-right: 6px;
        margin-bottom: 4px;
    }
    
    /* 隐藏Streamlit默认元素 */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


def main():
    # 初始化模型
    global collection, model
    if collection is None or model is None:
        collection, model = init_models()
    
    # 主布局：左侧输入 + 右侧结果
    col_left, col_right = st.columns([1, 2.5], gap="large")
    
    with col_left:
        # 卡片1：标题
        st.markdown('''
        <div class="header-card">
            <h1>Carbon Footprint Factor Selector</h1>
            <p>智能碳足迹因子选择器</p>
        </div>
        ''', unsafe_allow_html=True)
        
        # 卡片2：查询表单
        st.markdown('<div class="form-card">', unsafe_allow_html=True)
        
        with st.form("search_form"):
            st.markdown('<div class="query-label">查询条件</div>', unsafe_allow_html=True)
            st.markdown('<div class="form-area">', unsafe_allow_html=True)
            
            st.markdown('<div style="font-size:13px;font-weight:500;color:#374151;margin-bottom:6px;">CAS号</div>', unsafe_allow_html=True)
            cas_input = st.text_input("CAS号", placeholder="如：7439-89-6（可选）", label_visibility="collapsed")
            st.markdown('<div style="font-size:13px;font-weight:500;color:#374151;margin-bottom:6px;">名称 *</div>', unsafe_allow_html=True)
            product_input = st.text_input("名称", placeholder="如：生铁、碳素钢", label_visibility="collapsed")
            st.markdown('<div style="font-size:13px;font-weight:500;color:#374151;margin-bottom:6px;">工艺/路线</div>', unsafe_allow_html=True)
            process_input = st.text_input("工艺/路线", placeholder="如：转炉炼钢（可选）", label_visibility="collapsed")
            st.markdown('<div style="font-size:13px;font-weight:500;color:#374151;margin-bottom:6px;">备注</div>', unsafe_allow_html=True)
            remark_input = st.text_area("备注", placeholder="用途说明（可选）", label_visibility="collapsed", height=60)
            
            st.markdown('</div>', unsafe_allow_html=True)
            
            search_btn = st.form_submit_button("🔍 Search", use_container_width=True)
            
            st.markdown('<div class="hint-box"><p>💡 填写产品名称后点击 Search，系统返回评分≥60分的候选因子（最少6条，最多30条）</p></div>', unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)  # 关闭form-card
    
    with col_right:
        if search_btn and product_input:
            with st.spinner("正在检索..."):
                top_results, meta_info = search_and_recommend(
                    cas_input, product_input, process_input, remark_input
                )
            
            if top_results:
                # 统计信息
                stat_cols = st.columns(4)
                with stat_cols[0]:
                    st.markdown(f'''
                    <div class="stat-card">
                        <div class="stat-num">{len(top_results)}</div>
                        <div class="stat-label">匹配因子</div>
                    </div>
                    ''', unsafe_allow_html=True)
                with stat_cols[1]:
                    st.markdown(f'''
                    <div class="stat-card">
                        <div class="stat-num">{sum(1 for r in top_results if r['score'] >= 90)}</div>
                        <div class="stat-label">高分推荐</div>
                    </div>
                    ''', unsafe_allow_html=True)
                with stat_cols[2]:
                    st.markdown(f'''
                    <div class="stat-card">
                        <div class="stat-num">{sum(1 for r in top_results if not r['deductions'])}</div>
                        <div class="stat-label">完全匹配</div>
                    </div>
                    ''', unsafe_allow_html=True)
                with stat_cols[3]:
                    total_time = meta_info.get('total_time', 0)
                    st.markdown(f'''
                    <div class="stat-card" style="border-left-color:#3b82f6;">
                        <div class="stat-num" style="color:#3b82f6;">{total_time:.1f}s</div>
                        <div class="stat-label">总用时</div>
                    </div>
                    ''', unsafe_allow_html=True)
                
                st.markdown("<br>", unsafe_allow_html=True)
                
                # 筛选状态
                waste_str = "是" if meta_info['user_is_waste'] == True else ("否" if meta_info['user_is_waste'] == False else "不确定")
                infra_str = "是" if meta_info['user_is_infra'] == True else ("否" if meta_info['user_is_infra'] == False else "不确定")
                
                st.markdown(f'''
                <div style="background:white;padding:12px 20px;border-radius:8px;margin-bottom:16px;display:flex;gap:24px;">
                    <span><strong>废弃物判断：</strong><span style="color:{'#D32F2F' if meta_info['user_is_waste'] == True else ('#2EA266' if meta_info['user_is_waste'] == False else '#94a3b8')}">{waste_str}</span></span>
                    <span><strong>设施/设备判断：</strong><span style="color:{'#D32F2F' if meta_info['user_is_infra'] == True else ('#2EA266' if meta_info['user_is_infra'] == False else '#94a3b8')}">{infra_str}</span></span>
                </div>
                ''', unsafe_allow_html=True)
                
                # 关键词
                st.markdown(f'''
                <div style="background:white;padding:16px 20px;border-radius:8px;margin-bottom:16px;">
                    <div style="font-size:12px;color:#94a3b8;margin-bottom:8px;text-transform:uppercase;">检索关键词</div>
                    <span class="kw-tag">产品: {meta_info['product_kw_str'] if meta_info['product_kw_str'] != '无' else '-'}</span>
                    <span class="kw-tag" style="background:#FFF3E0;border-color:#FFCC80;color:#E65100;">工艺: {meta_info['process_kw_str'] if meta_info['process_kw_str'] != '无' else '-'}</span>
                </div>
                ''', unsafe_allow_html=True)
                
                # 结果卡片
                for i, item in enumerate(top_results, 1):
                    meta = item['meta']
                    score = item['score']
                    llm_score = item.get('llm_score', score)
                    llm_reason = item.get('llm_reason', '')
                    deductions = item['deductions']
                    geos = item['geographies']
                    
                    if score >= 90:
                        score_class = "score-high"
                        status_text = "优秀"
                    elif score >= 80:
                        score_class = "score-high"
                        status_text = "良好"
                    elif score >= 60:
                        score_class = "score-medium"
                        status_text = "一般"
                    else:
                        score_class = "score-low"
                        status_text = "需审核"
                    
                    product_name = meta.get('product_name', 'N/A')
                    activity_name = meta.get('activity_name', 'N/A')
                    sector = meta.get('sector', 'N/A')
                    cut_off = meta.get('cut_off', 'N/A')
                    special_activity = meta.get('special_activity', 'N/A')
                    cas_number_db = meta.get('cas_number', '')
                    time_period = item['time_period']
                    
                    deduct_str = ""
                    for d in deductions:
                        if "规则1" in d["规则"]:
                            deduct_str += f'<span style="background:#FFCDD2;color:#B71C1C;padding:2px 6px;border-radius:4px;font-size:11px;margin-right:4px;">规则1 {d["扣分"]}</span>'
                        elif "规则3" in d["规则"]:
                            deduct_str += f'<span style="background:#FFCDD2;color:#B71C1C;padding:2px 6px;border-radius:4px;font-size:11px;margin-right:4px;">规则3 {d["扣分"]}</span>'
                    
                    geo_html = "".join([f'<span class="geo-tag">{g}</span>' for g in geos])
                    
                    st.markdown(f'''
                    <div class="result-card">
                        <div style="display:flex;justify-content:space-between;align-items:start;">
                            <div style="flex:1;">
                                <div style="display:flex;align-items:center;gap:12px;margin-bottom:12px;">
                                    <span style="background:#2EA266;color:white;padding:4px 10px;border-radius:6px;font-size:12px;font-weight:600;">#{i}</span>
                                    <span style="background:#FFF9C4;padding:4px 10px;border-radius:6px;font-size:11px;color:#E65100;">
                                        LLM评分: {llm_score}分 {f'| {llm_reason}' if llm_reason else ''}
                                    </span>
                                    {deduct_str if deduct_str else '<span style="background:#E0E0E0;color:#2EA266;padding:2px 6px;border-radius:4px;font-size:11px;">无扣分</span>'}
                                </div>
                                <div style="display:flex;align-items:center;margin-bottom:4px;">
                                    <span style="background:#3b82f6;color:white;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:600;">Product</span>
                                    <h3 style="font-size:16px;font-weight:600;color:#0f172a;margin:0 0 0 8px;">{product_name}</h3>
                                </div>
                                <div style="display:flex;align-items:center;margin-bottom:16px;">
                                    <span style="background:#3b82f6;color:white;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:600;">Activity</span>
                                    <p style="font-size:14px;color:#475569;margin:0 0 0 8px;">{activity_name}</p>
                                </div>
                                <div style="display:flex;flex-wrap:wrap;gap:16px;font-size:13px;color:#334155;">
                                    <span><strong>Special:</strong> {special_activity}</span>
                                    <span><strong>Period:</strong> {time_period}</span>
                                    <span><strong>Cut-Off:</strong> {cut_off}</span>
                                    <span><strong>CAS:</strong> {cas_number_db if cas_number_db else '-'}</span>
                                </div>
                                <span style="display:inline-block;margin-top:12px;padding:4px 10px;background:#f1f5f9;color:#64748b;border-radius:6px;font-size:12px;">{sector}</span>
                            </div>
                            <div style="text-align:center;min-width:80px;">
                                <div class="score-circle {score_class}">
                                    <span style="font-size:18px;">{score}</span>
                                </div>
                                <span style="font-size:12px;font-weight:600;color:#64748b;margin-top:4px;display:block;">{status_text}</span>
                            </div>
                        </div>
                        <div style="margin-top:16px;padding-top:12px;border-top:1px solid #f1f5f9;">
                            <div style="font-size:11px;color:#94a3b8;text-transform:uppercase;margin-bottom:8px;">Geography</div>
                            {geo_html}
                        </div>
                    </div>
                    ''', unsafe_allow_html=True)
            else:
                st.warning("未找到匹配结果，请尝试其他关键词")
        else:
            st.markdown('''
            <div style="background:white;border-radius:12px;padding:80px 40px;text-align:center;color:#9ca3af;">
                <p style="font-size:16px;">输入产品名称开始检索</p>
            </div>
            ''', unsafe_allow_html=True)


if __name__ == "__main__":
    main()
