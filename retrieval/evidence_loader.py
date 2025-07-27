from retrieval.google.Image2text import get_text_using_image
from retrieval.google.Caption2image import get_image_using_caption
from retrieval.google.Caption2text import get_text_using_caption
from retrieval.google.question_gen import run_generation_pipeline
from retrieval.duckduckgo.evidence_search import get_evidence_news, get_evidence_text, get_evidence_images
import os
import json
import tqdm
from dotenv import load_dotenv
import re
load_dotenv()

untrusted_sources = {
    "www.facebook.com", "m.facebook.com", "www.reddit.com", "www.weibo.com", "twitter.com",
    "www.tiktok.com", "www.douyin.com", "www.instagram.com", "www.pinterest.com", "www.taobao.com",
    "www.jd.com", "www.amazon.com", "www.ebay.com", "www.imdb.com", "www.douban.com", 
    "steamcommunity.com", "m.ixigua.com", "www.bilibili.com", "www.netflix.com"
}

untrusted_sources_de = {
    "twitter.com", "pbs.twimg.com", "www.twitter.com"
}

def extract_domain(url):
    if not url:
        return None
    match = re.search(r'https?://([^/]+)', url)
    if match:
        return match.group(1)
    return None

def is_untrusted_evidence(evidence, domain_blocklist):
    if isinstance(evidence, dict):
        for key in ['img_link', 'domain', 'url']:
            if key in evidence:
                domain = extract_domain(evidence[key]) if key != 'domain' else evidence[key]
                if domain and domain in domain_blocklist:
                    return True
        for field in ['title', 'snippet', 'text', 'body']:
            if field in evidence and isinstance(evidence[field], str):
                for domain in domain_blocklist:
                    if domain in evidence[field]:
                        return True
    if isinstance(evidence, str):
        for domain in domain_blocklist:
            if domain in evidence:
                return True
    return False

"""
1. This file is primarily used for retrieving evidence data from various sources. 
It utilizes multiple external modules and APIs to achieve this functionality.
- `get_text_using_image`: Extracts text from images.
- `get_image_using_caption`: Generates images based on captions.
- `get_text_using_caption`: Generates text based on captions.
- `run_generation_pipeline`: Question generation pipeline.
- `get_evidence_news`, `get_evidence_text`, `get_evidence_images`: Retrieve news, text, and image evidence from DuckDuckGo.

2. The file defines a function `load_evidence` for loading evidence data. This function accepts three parameters:
1. `data`: A list containing sample data.
2. `include_evidences`: A list of integers specifying the types of evidence to include.
3. `cache_dir` and `use_cache`: Used for cache management.

3. The `load_evidence` function calls different APIs to obtain evidence based on the contents of `include_evidences` and stores it in the sample data.
`include_evidences` is a list of integers specifying the types of evidence to include.
- 1: Extract text from images.
- 2: Generate images based on captions.
- 3: Generate text based on captions.
- 4: Retrieve news from DuckDuckGo.
- 5: Retrieve text from DuckDuckGo.
- 6: Retrieve images from DuckDuckGo.
- 7: Generate questions and search for text evidence based on the questions.
- 8: Generate questions and search for image evidence based on the questions.
"""

def load_evidence(data, include_evidences, cache_dir="./evidence_cache", use_cache=True,filter_untrusted=True,top_k=5):
    domain_blocklist = untrusted_sources if filter_untrusted else untrusted_sources_de
    if not isinstance(include_evidences, list):
        raise ValueError(f"Expected include_evidences to be a list, but got {type(include_evidences)}")

    if not include_evidences:
        for sample in data:
            sample['evidence1'] = ""
            sample['evidence2'] = ""
            sample['evidence3'] = ""
            sample['evidence4'] = ""
            sample['evidence5'] = ""
            sample['evidence6'] = ""
            sample['evidence7'] = ""
            sample['evidence8'] = ""
        return data

    if 1 in include_evidences: 
        api_key = os.getenv("GOOGLE_VISION_API_KEY")
        text_search_query_num = 5
        for idx, sample in enumerate(data, start=1): 
            image_paths = sample.get('images', [])
            evidence_list = []
            
            for i, image_path in enumerate(image_paths):  
                print(f"Processing image: {image_path}")
                try:
                    uid = str(idx)  
                    annotations = get_text_using_image(
                        image_path=image_path,
                        save_folder_path=cache_dir,
                        api_key=api_key,
                        text_search_query_num=text_search_query_num,
                        uid=uid,
                        using_cached_evidence=use_cache
                    )
                    if annotations:
                        annotations = [ann for ann in annotations if not is_untrusted_evidence(ann, domain_blocklist)]
                    evidence_list.extend([f"[Title]: {ann['title']}\n[Text]: {ann['text']}\n[URL]: {ann['url']}" for ann in annotations])
                except Exception as e:
                    print(f"Error processing image {image_path}: {e}")
            print(type(evidence_list))
            #sample['evidence1'] = "\n\n".join(evidence_list[:top_k]) if evidence_list else ""
            sample['evidence1'] = "\n\n".join(evidence_list) if evidence_list else ""



    if 2 in include_evidences: 
        save_folder_path = f"./output/caption2image/"
        api_key = os.getenv("GOOGLE_VISION_API_KEY")
        cse_id = os.getenv("cse_id")
        image_search_query_num = 1
        using_cached_evidence = False
        base64 = False  
        os.makedirs(save_folder_path, exist_ok=True)

        for idx, sample in enumerate(data, start=1):  
            caption = sample['text'].strip('\'"')  
            evidence_list = []

            try:
                uid = str(idx) 
                annotations = get_image_using_caption(
                    text_query=caption,
                    save_folder_path=save_folder_path,
                    api_key=api_key,
                    cse_id=cse_id,
                    image_search_query_num=image_search_query_num,
                    uid=uid,
                    using_cached_evidence=using_cached_evidence,
                    base64=base64
                )
                if annotations:
                    annotations = [ann for ann in annotations if not is_untrusted_evidence(ann, domain_blocklist)]
                for ann in annotations:
                    if 'img_link' in ann and 'page_link' in ann and 'domain' in ann and 'snippet' in ann:
                        local_image_path = ann.get('local_image_path', None)
                        if local_image_path:
                            evidence_list.append(f"[local_image_path]: {local_image_path}")
                        else:
                            print(f"Missing local image path")
            
            except Exception as e:
                print(f"Error processing caption {caption}: {e}")

            sample['evidence2'] = "\n\n".join(evidence_list[:top_k]) if evidence_list else ""


    if 3 in include_evidences:  
        save_folder_path = f"./output/caption2text/" 
        api_key = os.getenv("GOOGLE_VISION_API_KEY")
        cse_id = os.getenv("cse_id")
        text_search_query_num = 2
        using_cached_evidence = False
        os.makedirs(save_folder_path, exist_ok=True)

        for idx, sample in enumerate(data, start=1):
            text_query = sample['text'].strip('\'"') 
            evidence_list = []

            try:
                uid = str(idx) 
                annotations = get_text_using_caption(
                    text_query=text_query,
                    save_folder_path=save_folder_path,
                    api_key=api_key,
                    cse_id=cse_id,
                    text_search_query_num=text_search_query_num,
                    uid=uid,
                    using_cached_evidence=using_cached_evidence,
                    do_domain_filter=False 
                )
                if annotations:
                    annotations = [ann for ann in annotations if not is_untrusted_evidence(ann, domain_blocklist)]
                for ann in annotations:
                    if 'text' in ann:
                        evidence_list.append(ann['text'])

                if evidence_list:
                    sample['evidence3'] = "\n\n".join(evidence_list[:top_k])
                else:
                    sample['evidence3'] = "" 

            except Exception as e:
                print(f"Error processing text query {text_query}: {e}")
                sample['evidence3'] = "" 

    if 4 in include_evidences: 
        save_folder_path = f"./output/duckduckgo_news/"
        os.makedirs(save_folder_path, exist_ok=True)

        for idx, sample in enumerate(data, start=1):
            text_query = sample['text'].strip('\'"')
            evidence_list = []

            try:
                evidence = get_evidence_news(text_query)
                
                if isinstance(evidence, str):
                    try:
                        evidence_dict = json.loads(evidence)
                        
                        if 'Information related to the text' in evidence_dict:
                            for entry in evidence_dict['Information related to the text']:
                                if "Body:" in entry:
                                    evidence_part = entry.split("Body:")[1].strip()
                                    evidence_list.append(f"{evidence_part}")
                    except json.JSONDecodeError as e:
                        print(f"Error parsing JSON evidence: {e}")

                if evidence_list:
                    sample['evidence4'] = "\n\n".join(evidence_list[:top_k])
                else:
                    sample['evidence4'] = ""

            except Exception as e:
                print(f"Error processing text query {text_query}: {e}")
                sample['evidence4'] = "" 


    if 5 in include_evidences: 
        save_folder_path = f"./output/duckduckgo_text/"
        os.makedirs(save_folder_path, exist_ok=True)

        for idx, sample in enumerate(data, start=1):
            text_query = sample['text'].strip('\'"')  
            evidence_list = []

            try:
                evidence = get_evidence_text(text_query)
                
                if isinstance(evidence, str):
                    try:
                        evidence_dict = json.loads(evidence)
                        
                        if 'Information related to the text' in evidence_dict:
                            for entry in evidence_dict['Information related to the text']:
                                if "Evidence:" in entry:
                                    evidence_part = entry.split("Evidence:")[1].strip()  
                                    evidence_list.append(f"{evidence_part}")
                    except json.JSONDecodeError as e:
                        print(f"Error parsing JSON evidence: {e}")
                
                if evidence_list:
                    sample['evidence5'] = "\n\n".join(evidence_list[:top_k])
                else:
                    sample['evidence5'] = ""  

            except Exception as e:
                print(f"Error processing text query {text_query}: {e}")
                sample['evidence5'] = "" 

    if 6 in include_evidences: 
        save_folder_path = f"./output/duckduckgo_images/"
        os.makedirs(save_folder_path, exist_ok=True)

        for idx, sample in enumerate(data, start=1):
            text_query = sample['text'].strip('\'"')
            evidence_list = []

            try:
                evidence = get_evidence_images(text_query)
                print(evidence)
                print(type(evidence))
                if isinstance(evidence, str):
                    try:
                        evidence_dict = json.loads(evidence)
                        
                        if 'Information related to the text' in evidence_dict:
                            for entry in evidence_dict['Information related to the text']:
                                if "Image:" in entry:
                                    image_part = entry.split("Image:")[1].strip()
                                    evidence_list.append(f"[Image Evidence]: {image_part}")
                    except json.JSONDecodeError as e:
                        print(f"Error parsing JSON evidence: {e}")
                
                if evidence_list:
                    sample['evidence6'] = "\n\n".join(evidence_list[:top_k])
                else:
                    sample['evidence6'] = ""  

            except Exception as e:
                print(f"Error processing text query {text_query}: {e}")
                sample['evidence6'] = "" 

    if 7 in include_evidences:
        print("Running question generation and text retrieval...")
        run_generation_pipeline(data, split="test") 
        text_queries = []
        for i in range(len(data)):
            file_path = f"/home/han.zeyu/XYZ/outputs/generated_questions_temp/test/{i}/question_gen/annotation.json"
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    gen_result = json.load(f)

                    text_query = gen_result.get("text_evidence_query", "")
                    uncertainty = gen_result.get("uncertainty", "")

                    data[i]['text_evidence_query'] = text_query
                    data[i]['uncertainty'] = uncertainty
                    text_queries.append(text_query if text_query else "")

                    print(f"[{i}] text_evidence_query:", text_query)
                    print(f"[{i}] uncertainty:", uncertainty)

            except Exception as e:
                print(f"Error loading annotation for index {i}: {e}")
                data[i]['text_evidence_query'] = ""
                data[i]['uncertainty'] = ""
                text_queries.append("")

        save_folder_path = f"./output/gen_question/caption2text/test"
        os.makedirs(save_folder_path, exist_ok=True)

        api_key = os.getenv("GOOGLE_VISION_API_KEY")  
        cse_id = os.getenv("cse_id")
        text_search_query_num = 2
        using_cached_evidence = False
        do_domain_filter = False

        for i, text_query in enumerate(text_queries):
            if not text_query.strip():
                data[i]['evidence7'] = []
                continue

            uid = str(i)
            text_query = text_query.strip('\'"')
            try:
                annotations = get_text_using_caption(
                    text_query=text_query,
                    save_folder_path=save_folder_path,
                    api_key=api_key,
                    cse_id=cse_id,
                    text_search_query_num=text_search_query_num,
                    uid=uid,
                    using_cached_evidence=using_cached_evidence,
                    do_domain_filter=do_domain_filter
                )
                if annotations:
                    annotations = [ann for ann in annotations if not is_untrusted_evidence(ann, domain_blocklist)]
                for ann in annotations:
                    ann['query'] = data[i].get('text_evidence_query', "")
                    ann['question'] = data[i].get('uncertainty', "")

                data[i]['evidence7'] = annotations[:top_k] if annotations else []
            except Exception as e:
                print(f"Error retrieving text for index {i}: {e}")
                data[i]['evidence7'] = []

    

    if 8 in include_evidences:
        print("Running question generation and image retrieval...")
        run_generation_pipeline(data, split="test")  
        caption = []
        for i in range(len(data)):
            file_path = f"/home/han.zeyu/XYZ/outputs/generated_questions_temp/test/{i}/question_gen/annotation.json"
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    gen_result = json.load(f)

                    question_gen = gen_result.get("image_evidence_query", "")
                    data[i]['image_evidence_query'] = question_gen
                    caption.append(question_gen if question_gen else "")

                    uncertainty = gen_result.get("uncertainty", "")
                    data[i]['uncertainty'] = uncertainty

                    print(f"[{i}] image_evidence_query:", question_gen)
                    print(f"[{i}] uncertainty:", uncertainty)

            except Exception as e:
                print(f"Error loading annotation for index {i}: {e}")
                caption.append("")
                data[i]['image_evidence_query'] = ""
                data[i]['uncertainty'] = ""

        save_folder_path = f"./output/gen_question/caption2image/test"
        os.makedirs(save_folder_path, exist_ok=True)

        api_key = os.getenv("GOOGLE_VISION_API_KEY")
        cse_id = os.getenv("cse_id")
        image_search_query_num = 1
        using_cached_evidence = False
        base64 = False

        for i, text_query in enumerate(caption):
            if not text_query.strip():
                data[i]['evidence8'] = []
                continue

            uid = str(i)
            text_query = text_query.strip('\'"')
            try:
                annotations = get_image_using_caption(
                    text_query=text_query,
                    save_folder_path=save_folder_path,
                    api_key=api_key,
                    cse_id=cse_id,
                    image_search_query_num=image_search_query_num,
                    uid=uid,
                    using_cached_evidence=using_cached_evidence,
                    base64=base64
                )
                if annotations:
                    annotations = [ann for ann in annotations if not is_untrusted_evidence(ann, domain_blocklist)]
                for ann in annotations:
                    ann['query'] = data[i].get('image_evidence_query', "")
                    ann['question'] = data[i].get('uncertainty', "")

                data[i]['evidence8'] = annotations[:top_k] if annotations else []
            except Exception as e:
                print(f"Error retrieving image for index {i}: {e}")
                data[i]['evidence8'] = []

    return data