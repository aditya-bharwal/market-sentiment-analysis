import os
import json
import re
import datetime
import pandas as pd  # type: ignore
import yfinance as yf  # type: ignore
import ollama  # type: ignore

# ==========================================
# 1. Global Configuration (Defaults)
# ==========================================
TARGET_TICKERS = ['AAPL', 'MSFT', 'TSLA']
OLLAMA_MODEL = 'gemma4:31b-mxfp8'

SYSTEM_PROMPT = """You are an expert quantitative financial analyst specializing in alternative data and market sentiment.
Analyze the provided financial news headline for the specified ticker and evaluate its short-to-medium term impact on the stock's price based on core market mechanics (e.g., supply/demand shifts, valuation adjustments, regulatory risks, macroeconomic factors, or changes in guidance/earnings expectations).

Provide:
1. "score": A normalized float between -1.0 (extremely bearish) and 1.0 (extremely bullish). Standardize as:
   - 1.0 to 0.5: Highly positive catalyst (e.g., earnings beat, new major partnership, successful product launch).
   - 0.4 to 0.1: Minor positive news or general tailwinds.
   - 0.0: Neutral news, no clear material impact, or mixed/offsetting factors.
   - -0.1 to -0.4: Minor negative news or general headwinds.
   - -0.5 to -1.0: Severe negative catalyst (e.g., earnings miss, regulatory penalty, executive departures, product delays).
2. "explanation": A concise, one-sentence rationale explaining the specific financial or market mechanic driving the score.

Constraint: Respond ONLY with a valid RFC 8259 compliant JSON object. Do not include any markdown syntax, code block formatting (such as ```json), introductory text, conversational filler, or trailing explanations.

Example JSON output structure:
{"score": 0.75, "explanation": "Expected revenue growth from the new partnership is likely to expand operating margins and exceed consensus estimates."}"""

# ==========================================
# Validation and Filtering Helpers
# ==========================================
def validate_ollama_model(model_name):
    """
    Verifies if the specified Ollama model is available locally.
    Returns True if available, False otherwise.
    """
    try:
        local_models = ollama.list()
        models_list = []
        if isinstance(local_models, dict):
            models_list = local_models.get("models", [])
        elif hasattr(local_models, "models"):
            models_list = local_models.models
        else:
            models_list = list(local_models)
            
        installed_names = []
        for m in models_list:
            if isinstance(m, dict):
                name = m.get("name")
            elif hasattr(m, "name"):
                name = m.name
            elif hasattr(m, "model"):
                name = m.model
            else:
                name = str(m)
                
            if name:
                installed_names.append(name.lower())
                
        model_lower = model_name.lower()
        for name in installed_names:
            if model_lower == name or model_lower + ":latest" == name or name.startswith(model_lower + ":"):
                return True
                
        print(f"\nWarning: Model '{model_name}' was not found in local Ollama instance.")
        if installed_names:
            print(f"Installed models found: {', '.join(installed_names)}")
        else:
            print("No local models found. You may need to run 'ollama pull <model>'.")
        return False
    except Exception as e:
        print(f"\nWarning: Could not connect to local Ollama API to list models: {e}")
        print("Please ensure your local Ollama daemon is running (`ollama serve`).")
        return False

def get_user_tickers():
    """
    Prompts the user for a comma-separated list of tickers and validates their format.
    Repeats until at least one valid ticker is provided.
    """
    ticker_pattern = re.compile(r"^[A-Z0-9.-]{1,10}$")
    
    while True:
        user_input = input("\nEnter target tickers (comma-separated, e.g., AAPL, MSFT, TSLA): ").strip()
        if not user_input:
            print("No input provided. Please enter at least one ticker.")
            continue
            
        raw_tickers = [t.strip().upper() for t in user_input.split(",")]
        valid_tickers = []
        
        for t in raw_tickers:
            if not t:
                continue
            if not ticker_pattern.match(t):
                print(f"Skipping '{t}': Invalid ticker format (alphanumeric, dots, hyphens only, max 10 chars).")
                continue
            if t not in valid_tickers:
                valid_tickers.append(t)
                
        if valid_tickers:
            print(f"Validated target tickers: {valid_tickers}")
            return valid_tickers
            
        print("No valid tickers identified. Please try again.")

def get_user_model():
    """
    Prompts the user for the Ollama model name, defaulting to a standard option.
    """
    default_model = "gemma4:31b-mxfp8"
    user_input = input(f"Enter local Ollama model name [Default: {default_model}]: ").strip()
    model_name = user_input if user_input else default_model
    validate_ollama_model(model_name)
    return model_name

def get_company_name(ticker, ticker_obj=None):
    """
    Retrieves the company name for a ticker, using a local mapping or querying yfinance as fallback.
    """
    mapping = {
        "AAPL": "Apple",
        "MSFT": "Microsoft",
        "TSLA": "Tesla",
        "NVDA": "Nvidia",
        "AMZN": "Amazon",
        "GOOG": "Google",
        "GOOGL": "Google",
        "META": "Meta",
        "NFLX": "Netflix",
        "AMD": "AMD",
        "INTC": "Intel",
        "BABA": "Alibaba",
        "DIS": "Disney",
    }
    t_upper = ticker.upper()
    if t_upper in mapping:
        return mapping[t_upper]
        
    if ticker_obj:
        try:
            info = ticker_obj.info
            name = info.get("longName") or info.get("shortName")
            if name:
                # Clean up name, e.g. "Apple Inc." -> "Apple"
                for suffix in [" Inc.", " Corp.", " Corporation", " Co.", " plc", " Ltd.", " Limited"]:
                    if name.endswith(suffix):
                        name = name[:-len(suffix)]
                return name.strip()
        except Exception:
            pass
            
    return ticker

def is_article_related(item, content_dict, ticker, company_name=None):
    """
    Determines if the news article is actually related to the target ticker symbol.
    Checks tags, finance stockTickers, and falls back to matching the ticker or company name in the title/summary.
    """
    target = ticker.upper()
    tagged_symbols = set()
    
    # 1. Scan relatedTickers
    for data in [item, content_dict]:
        tickers = data.get("relatedTickers")
        if isinstance(tickers, list):
            for t in tickers:
                if isinstance(t, str):
                    tagged_symbols.add(t.strip().upper())
                elif isinstance(t, dict) and "symbol" in t:
                    tagged_symbols.add(str(t["symbol"]).strip().upper())
                    
        # 2. Scan finance -> stockTickers
        finance_data = data.get("finance")
        if isinstance(finance_data, dict):
            stock_tickers = finance_data.get("stockTickers")
            if isinstance(stock_tickers, list):
                for t in stock_tickers:
                    if isinstance(t, str):
                        tagged_symbols.add(t.strip().upper())
                    elif isinstance(t, dict):
                        symbol = t.get("symbol") or t.get("ticker")
                        if symbol:
                            tagged_symbols.add(str(symbol).strip().upper())
                            
    # If Yahoo explicitly tagged target ticker in the metadata, it's a match!
    if tagged_symbols and target in tagged_symbols:
        return True
        
    # 3. Fallback: Check if the ticker itself or the company name is mentioned in the title/summary
    title = (
        item.get("title") or item.get("headline") or item.get("summary") or
        content_dict.get("title") or content_dict.get("headline") or content_dict.get("summary")
    )
    if title:
        # Match ticker symbol (e.g. \bAAPL\b)
        if re.search(rf"\b{re.escape(target)}\b", title, re.IGNORECASE):
            return True
            
        # Match company name (e.g. \bApple\b)
        if company_name:
            if re.search(rf"\b{re.escape(company_name)}\b", title, re.IGNORECASE):
                return True
                
    return False

# ==========================================
# 2. Data Ingestion Module
# ==========================================
def fetch_ticker_news(tickers, max_headlines=10, days_back=None):
    """
    Fetches the most recent news headlines for target tickers using yfinance.
    
    Args:
        tickers (list): List of ticker strings.
        max_headlines (int): Maximum number of headlines to process per ticker.
        days_back (int): Optional number of days of history to limit articles to (1=today only, 2=today+yesterday, etc.).
        
    Returns:
        pd.DataFrame: Clean structured DataFrame containing news headlines and metadata.
    """
    news_data = []
    
    for ticker in tickers:
        print(f"Fetching news for {ticker}...")
        try:
            ticker_obj = yf.Ticker(ticker)
            ticker_news = ticker_obj.news
            
            if not ticker_news:
                print(f"No news found for {ticker}.")
                continue
                
            # Get company name for fallback title checking
            company_name = get_company_name(ticker, ticker_obj)
            
            # Slice to max headlines only if not filtering by historical days cutoff
            if days_back is None:
                ticker_news = ticker_news[:max_headlines]
            print(f"Processing {len(ticker_news)} raw news items for {ticker}.")
            
            for idx, item in enumerate(ticker_news):
                # Diagnostics for structure debugging
                if idx == 0:
                    keys_info = list(item.keys()) if isinstance(item, dict) else type(item)
                    print(f"Debug: First news item structure for {ticker}: {keys_info}")
                    if isinstance(item, dict) and "content" in item:
                        content_val = item["content"]
                        content_keys = list(content_val.keys()) if isinstance(content_val, dict) else type(content_val)
                        print(f"Debug: Nested 'content' structure for {ticker}: {content_keys}")
                        if isinstance(content_val, dict):
                            sample_dict = {k: str(v)[:50] for k, v in list(content_val.items())[:5]}
                            print(f"Debug: Nested 'content' sample: {sample_dict}")
                            print(f"Debug: Nested 'content' finance: {content_val.get('finance')}")
                
                if not isinstance(item, dict):
                    print(f"Debug: News item {idx} is not a dictionary: {type(item)}")
                    continue
                    
                # Extract 'content' if nested under Yahoo's new schema
                content_dict = item.get("content", {})
                if not isinstance(content_dict, dict):
                    content_dict = {}
                    
                # Extract title and timestamp with robust fallbacks from both top-level and nested content
                title = (
                    item.get("title") or item.get("headline") or item.get("summary") or
                    content_dict.get("title") or content_dict.get("headline") or content_dict.get("summary")
                )
                
                publish_time_raw = (
                    item.get("providerPublishTime") or item.get("publishTime") or item.get("pubDate") or item.get("pubdate") or
                    content_dict.get("providerPublishTime") or content_dict.get("publishTime") or content_dict.get("pubDate") or content_dict.get("pubdate")
                )
                
                # Check for other potential timestamp fields
                if publish_time_raw is None:
                    for time_key in ["date", "time", "timestamp", "published", "publishedAt", "publish_date", "published_at", "created"]:
                        if time_key in item:
                            publish_time_raw = item[time_key]
                            break
                        if time_key in content_dict:
                            publish_time_raw = content_dict[time_key]
                            break
                
                if not title or publish_time_raw is None:
                    print(f"Debug: Skipped item {idx} due to missing fields (Has Title: {title is not None}, Has Time: {publish_time_raw is not None})")
                    continue
                    
                # Filter out articles about unrelated companies
                if not is_article_related(item, content_dict, ticker, company_name=company_name):
                    print(f"Debug: Skipped item {idx} - not related to {ticker}.")
                    continue
                
                # Parse timestamp and convert to clean human readable UTC format
                parsed_dt = None
                
                # Check if it's a numeric timestamp (Unix epoch)
                is_numeric = False
                if isinstance(publish_time_raw, (int, float)):
                    is_numeric = True
                elif isinstance(publish_time_raw, str):
                    clean_str = publish_time_raw.strip()
                    if clean_str.isdigit() or (clean_str.replace('.', '', 1).isdigit() and clean_str.count('.') <= 1):
                        is_numeric = True
                        
                if is_numeric:
                    try:
                        timestamp_val = float(publish_time_raw)
                        parsed_dt = datetime.datetime.fromtimestamp(
                            timestamp_val, tz=datetime.timezone.utc
                        )
                    except Exception as e:
                        print(f"Error parsing numerical timestamp {publish_time_raw}: {e}")
                else:
                    try:
                        date_str = str(publish_time_raw).strip()
                        if date_str.endswith('Z'):
                            date_str = date_str[:-1] + '+00:00'
                        parsed_dt = datetime.datetime.fromisoformat(date_str)
                    except Exception:
                        try:
                            # Fallback using pandas
                            parsed_dt = pd.to_datetime(publish_time_raw)
                            if parsed_dt.tzinfo is None:
                                parsed_dt = parsed_dt.tz_localize('UTC')
                            else:
                                parsed_dt = parsed_dt.tz_convert('UTC')
                        except Exception as e:
                            print(f"Error parsing string timestamp {publish_time_raw}: {e}")
                            
                # Check historical days window if specified
                if days_back is not None:
                    if parsed_dt is None:
                        print(f"Debug: Skipped item {idx} - could not parse timestamp for date cutoff check.")
                        continue
                    current_utc = datetime.datetime.now(datetime.timezone.utc)
                    cutoff_date = (current_utc - datetime.timedelta(days=days_back - 1)).date()
                    if parsed_dt.date() < cutoff_date:
                        print(f"Debug: Skipped item {idx} - older than {days_back} days cutoff ({cutoff_date}).")
                        continue
                            
                if parsed_dt:
                    try:
                        if hasattr(parsed_dt, "astimezone") and parsed_dt.tzinfo is not None:
                            parsed_dt = parsed_dt.astimezone(datetime.timezone.utc)
                        publish_time = parsed_dt.strftime("%Y-%m-%d %I:%M %p UTC")
                    except Exception as e:
                        print(f"Error formatting datetime {parsed_dt}: {e}")
                        publish_time = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %I:%M %p UTC")
                else:
                    publish_time = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %I:%M %p UTC")
                
                news_data.append({
                    "Timestamp": publish_time,
                    "Ticker": ticker,
                    "Headline": title
                })
        except Exception as e:
            print(f"Failed to fetch news for {ticker}: {e}")
            
    return pd.DataFrame(news_data)

# ==========================================
# 3. Local LLM Integration & Sentiment Engine
# ==========================================
def clean_llm_response(response_text):
    """
    Cleans the raw response text from the LLM to extract the JSON substring.
    """
    if not response_text:
        return ""
        
    # Strip leading/trailing whitespaces
    text = response_text.strip()
    
    # Check if enclosed in markdown JSON block
    match = re.search(r"```json\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1)
        
    # Check if enclosed in any generic code block
    match = re.search(r"```\s*(\{.*?\})\s*```", text, re.DOTALL)
    if match:
        return match.group(1)
        
    # Find first '{' and last '}' to extract raw JSON
    start_idx = text.find("{")
    end_idx = text.rfind("}")
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        return text[start_idx:end_idx + 1]
        
    return text

def analyze_sentiment(ticker, headline):
    """
    Calls the local Ollama API to score and explain the sentiment of a headline.
    
    Args:
        ticker (str): Ticker associated with the headline.
        headline (str): The headline text.
        
    Returns:
        dict: A dictionary containing "score" (float) and "explanation" (str).
    """
    user_message = f"Ticker: {ticker}\nHeadline: {headline}"
    
    try:
        # Request to the local Ollama endpoint
        response = ollama.chat(
            model=OLLAMA_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message}
            ],
            options={"temperature": 0.0} # Temperature 0 to enforce deterministic analysis
        )
        
        # Extract content robustly (handles both dict and Pydantic/object formats returned by various ollama-python versions)
        raw_content = ""
        if response:
            if hasattr(response, 'message'):
                message = response.message
                if hasattr(message, 'content'):
                    raw_content = message.content
                elif isinstance(message, dict):
                    raw_content = message.get('content', '')
            elif isinstance(response, dict):
                raw_content = response.get("message", {}).get("content", "")
            
            # Fallback check if content was nested differently
            if not raw_content:
                if hasattr(response, 'content'):
                    raw_content = response.content
                elif isinstance(response, dict):
                    raw_content = response.get('content', '')

        cleaned_content = clean_llm_response(raw_content)
        parsed_json = json.loads(cleaned_content)
        
        # Extract score with synonyms support to handle minor LLM hallucinations/deviations
        score = None
        for key in ["score", "sentiment_score", "sentiment", "val"]:
            if key in parsed_json:
                try:
                    score = float(parsed_json[key])
                    break
                except (ValueError, TypeError):
                    continue
        
        # Extract explanation with synonyms support
        explanation = None
        for key in ["explanation", "rationale", "reason", "analysis", "description"]:
            if key in parsed_json:
                explanation = str(parsed_json[key]).strip()
                break
                
        if score is None or explanation is None:
            raise KeyError("JSON missing required 'score' or 'explanation' fields.")
            
        # Enforce range limits
        score = max(-1.0, min(1.0, score))
        
        return {"score": score, "explanation": explanation}
        
    except (json.JSONDecodeError, KeyError, ValueError) as pe:
        print(f"Parsing error for {ticker} headline '{headline[:30]}...': {pe}")
        return {
            "score": 0.0,
            "explanation": f"Error parsing LLM response. Raw output: {raw_content[:100]}"
        }
    except Exception as e:
        print(f"API or unexpected error for {ticker} headline '{headline[:30]}...': {e}")
        return {
            "score": 0.0,
            "explanation": f"Exception encountered: {str(e)[:100]}"
        }

# ==========================================
# 4. Signal Generation & Data Storage
# ==========================================
def append_signals_to_csv(signals_df, filename="sentiment_signals.csv"):
    """
    Appends the analyzed signals DataFrame to the CSV storage file.
    
    Args:
        signals_df (pd.DataFrame): DataFrame containing signals to store.
        filename (str): Name of the target CSV file.
    """
    if signals_df.empty:
        print("No new signals to write.")
        return
        
    # Ensure the parent directory exists
    parent_dir = os.path.dirname(os.path.abspath(filename))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    file_exists = os.path.exists(filename)
    
    try:
        # Append to CSV; include header only if the file is newly created
        signals_df.to_csv(filename, mode='a', header=not file_exists, index=False)
        print(f"Successfully appended {len(signals_df)} signal(s) to {filename}.")
    except Exception as e:
        print(f"Failed to write signals to CSV: {e}")

# ==========================================
# Main Orchestration Loop
# ==========================================
def get_user_max_headlines():
    """
    Prompts the user for the maximum number of headlines to process per ticker.
    Allows -1 to select filtering by days back instead of item count.
    """
    while True:
        user_input = input("Enter maximum headlines to process per ticker [Default: 10, or -1 to select by days-back]: ").strip()
        if not user_input:
            return 10
        try:
            val = int(user_input)
            if val == -1 or val > 0:
                return val
            print("Please enter a positive integer greater than 0, or -1.")
        except ValueError:
            print("Invalid input. Please enter an integer.")

def get_user_days_back():
    """
    Prompts the user for the number of history days to pull from when max_headlines is -1.
    """
    while True:
        user_input = input("Enter how far back to pull headlines (in days, where 1=today only, 2=today/yesterday, etc.): ").strip()
        try:
            val = int(user_input)
            if val > 0:
                return val
            print("Please enter a positive integer greater than 0.")
        except ValueError:
            print("Invalid input. Please enter a positive integer.")

# ==========================================
# Main Orchestration Loop
# ==========================================
def main():
    print("Alternative Data Sentiment Analyzer Started.")
    
    # Dynamically prompt for tickers, local Ollama model, and limits at runtime
    global TARGET_TICKERS, OLLAMA_MODEL
    try:
        TARGET_TICKERS = get_user_tickers()
        OLLAMA_MODEL = get_user_model()
        max_headlines = get_user_max_headlines()
        days_back = None
        if max_headlines == -1:
            days_back = get_user_days_back()
            # Disable strict slicing count to fetch all available feed history
            max_headlines = 1000
    except (KeyboardInterrupt, SystemExit):
        print("\nExecution cancelled by user. Exiting.")
        return
    except Exception as e:
        print(f"\nError in configuration initialization: {e}")
        return
    
    # 1. Fetch recent news
    news_df = fetch_ticker_news(TARGET_TICKERS, max_headlines=max_headlines, days_back=days_back)
    
    if news_df.empty:
        print("No new headlines ingested. Exiting.")
        return
        
    print(f"\nIngested {len(news_df)} headlines. Running sentiment analysis...")
    
    # 2. Process sentiment analysis for each headline
    scores = []
    explanations = []
    
    for idx, row in news_df.iterrows():
        ticker = row["Ticker"]
        headline = row["Headline"]
        
        print(f"Analyzing [{ticker}]: {headline[:50]}...")
        sentiment = analyze_sentiment(ticker, headline)
        
        scores.append(sentiment["score"])
        explanations.append(sentiment["explanation"])
        
    # Add sentiment columns to DataFrame
    news_df["Sentiment_Score"] = scores
    news_df["Explanation"] = explanations
    
    # Reorder columns to align with required CSV headers
    # Required: Timestamp, Ticker, Headline, Sentiment_Score, Explanation
    output_df = news_df[["Timestamp", "Ticker", "Headline", "Sentiment_Score", "Explanation"]]
    
    # Filter out neutral sentiment rows (0.0 scores) to keep CSV concise and actionable
    initial_len = len(output_df)
    output_df = output_df[output_df["Sentiment_Score"] != 0.0]
    removed_count = initial_len - len(output_df)
    if removed_count > 0:
        print(f"Filtered out {removed_count} neutral (0.0) sentiment headline(s).")
        
    # 3. Store signals
    append_signals_to_csv(output_df)
    print("Sentiment analysis run complete.")

if __name__ == "__main__":
    main()
