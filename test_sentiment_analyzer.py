import unittest
from unittest.mock import patch, MagicMock
import os
import json
import pandas as pd  # type: ignore

# Import the functions to test
import sentiment_analyzer

class TestSentimentAnalyzer(unittest.TestCase):

    def setUp(self):
        self.test_csv = "test_sentiment_signals.csv"
        if os.path.exists(self.test_csv):
            os.remove(self.test_csv)

    def tearDown(self):
        if os.path.exists(self.test_csv):
            os.remove(self.test_csv)

    def test_clean_llm_response_clean_json(self):
        raw = '{"score": 0.5, "explanation": "Positive earnings report."}'
        cleaned = sentiment_analyzer.clean_llm_response(raw)
        self.assertEqual(cleaned, raw)

    def test_clean_llm_response_markdown_json(self):
        raw = '```json\n{"score": -0.8, "explanation": "Regulatory penalty."}\n```'
        cleaned = sentiment_analyzer.clean_llm_response(raw)
        expected = '{"score": -0.8, "explanation": "Regulatory penalty."}'
        self.assertEqual(cleaned, expected)

    def test_clean_llm_response_with_text_wrapper(self):
        raw = 'Analysis results: {"score": 0.2, "explanation": "Mild growth."} - end of response'
        cleaned = sentiment_analyzer.clean_llm_response(raw)
        expected = '{"score": 0.2, "explanation": "Mild growth."}'
        self.assertEqual(cleaned, expected)

    @patch('ollama.chat')
    def test_analyze_sentiment_success(self, mock_chat):
        # Setup mock response
        mock_chat.return_value = {
            "message": {
                "content": '{"score": 0.75, "explanation": "Strong product demand forecast."}'
            }
        }
        
        result = sentiment_analyzer.analyze_sentiment("AAPL", "Apple announces new dynamic product lineup.")
        self.assertEqual(result["score"], 0.75)
        self.assertEqual(result["explanation"], "Strong product demand forecast.")

    @patch('ollama.chat')
    def test_analyze_sentiment_malformed_json_fallback(self, mock_chat):
        # Setup mock response with malformed content
        mock_chat.return_value = {
            "message": {
                "content": "This is a bad response that is not JSON."
            }
        }
        
        result = sentiment_analyzer.analyze_sentiment("AAPL", "Some news headline.")
        self.assertEqual(result["score"], 0.0)
        self.assertTrue("Error parsing" in result["explanation"])

    @patch('ollama.chat')
    def test_analyze_sentiment_missing_keys_fallback(self, mock_chat):
        # Setup mock response missing any convertible score keys
        mock_chat.return_value = {
            "message": {
                "content": '{"sentiment": "not-a-float-value", "reason": "No valid score"}'
            }
        }
        
        result = sentiment_analyzer.analyze_sentiment("AAPL", "Some news headline.")
        self.assertEqual(result["score"], 0.0)
        self.assertTrue("Error parsing" in result["explanation"])

    @patch('ollama.chat')
    def test_analyze_sentiment_pydantic_response(self, mock_chat):
        # Create a mock object that mimics Pydantic response of modern ollama-python versions
        class MockMessage:
            def __init__(self, content):
                self.content = content
                
        class MockResponse:
            def __init__(self, content):
                self.message = MockMessage(content)
                
        mock_chat.return_value = MockResponse('{"score": 0.9, "explanation": "Excellent customer reception."}')
        
        result = sentiment_analyzer.analyze_sentiment("AAPL", "Product receives highly favorable reviews.")
        self.assertEqual(result["score"], 0.9)
        self.assertEqual(result["explanation"], "Excellent customer reception.")

    @patch('ollama.chat')
    def test_analyze_sentiment_synonym_keys(self, mock_chat):
        # Use synonym keys 'sentiment_score' and 'rationale'
        mock_chat.return_value = {
            "message": {
                "content": '{"sentiment_score": -0.6, "rationale": "High inflation reduces purchasing power."}'
            }
        }
        
        result = sentiment_analyzer.analyze_sentiment("AAPL", "Inflation report.")
        self.assertEqual(result["score"], -0.6)
        self.assertEqual(result["explanation"], "High inflation reduces purchasing power.")

    @patch('yfinance.Ticker')
    def test_fetch_ticker_news(self, mock_ticker):
        # Mock the news property of Ticker with integer and ISO string timestamps
        mock_news_data = [
            {
                "title": "Microsoft acquires new startup",
                "providerPublishTime": 1719888000, # 2024-07-02 02:40 AM UTC
                "publisher": "Reuters",
                "link": "https://example.com",
                "relatedTickers": ["MSFT"]
            },
            {
                "title": "Microsoft reports stellar earnings",
                "providerPublishTime": "2026-07-06T18:48:19Z", # ISO string format
                "publisher": "Bloomberg",
                "link": "https://example.com",
                "relatedTickers": ["MSFT"]
            }
        ]
        
        # Setup the mock instance
        mock_instance = MagicMock()
        mock_instance.news = mock_news_data
        mock_ticker.return_value = mock_instance
        
        df = sentiment_analyzer.fetch_ticker_news(["MSFT"], max_headlines=5)
        
        self.assertEqual(len(df), 2)
        self.assertEqual(df.iloc[0]["Ticker"], "MSFT")
        self.assertEqual(df.iloc[0]["Headline"], "Microsoft acquires new startup")
        self.assertEqual(df.iloc[0]["Timestamp"], "2024-07-02 02:40 AM UTC")
        
        self.assertEqual(df.iloc[1]["Ticker"], "MSFT")
        self.assertEqual(df.iloc[1]["Headline"], "Microsoft reports stellar earnings")
        self.assertEqual(df.iloc[1]["Timestamp"], "2026-07-06 06:48 PM UTC")

    def test_append_signals_to_csv_new_and_existing(self):
        # Create test signals DataFrame
        signals_data = [
            {
                "Timestamp": "2026-07-06T12:00:00Z",
                "Ticker": "AAPL",
                "Headline": "Apple stock climbs on launch",
                "Sentiment_Score": 0.8,
                "Explanation": "Product launch drives investor enthusiasm."
            }
        ]
        df = pd.DataFrame(signals_data)
        
        # 1. Test creation
        sentiment_analyzer.append_signals_to_csv(df, filename=self.test_csv)
        self.assertTrue(os.path.exists(self.test_csv))
        
        # Read and check headers/values
        df_read = pd.read_csv(self.test_csv)
        self.assertEqual(list(df_read.columns), ["Timestamp", "Ticker", "Headline", "Sentiment_Score", "Explanation"])
        self.assertEqual(df_read.iloc[0]["Ticker"], "AAPL")
        
        # 2. Test append
        signals_data_2 = [
            {
                "Timestamp": "2026-07-06T13:00:00Z",
                "Ticker": "TSLA",
                "Headline": "Tesla factory production slows down",
                "Sentiment_Score": -0.5,
                "Explanation": "Production slowdown could reduce near term sales."
            }
        ]
        df2 = pd.DataFrame(signals_data_2)
        
        sentiment_analyzer.append_signals_to_csv(df2, filename=self.test_csv)
        
        # Read and check row count
        df_read_after = pd.read_csv(self.test_csv)
        self.assertEqual(len(df_read_after), 2)
        self.assertEqual(df_read_after.iloc[1]["Ticker"], "TSLA")
    @patch('ollama.list')
    def test_validate_ollama_model_available(self, mock_list):
        # Mock lists Pydantic or object-like response
        class MockModel:
            def __init__(self, name):
                self.name = name
        
        mock_list.return_value = [MockModel("gemma4:31b-mxfp8"), MockModel("llama3")]
        
        # Test exact match
        self.assertTrue(sentiment_analyzer.validate_ollama_model("gemma4:31b-mxfp8"))
        # Test lowercase / case-insensitive match
        self.assertTrue(sentiment_analyzer.validate_ollama_model("GEMMA4:31b-mxfp8"))
        # Test missing model
        self.assertFalse(sentiment_analyzer.validate_ollama_model("nonexistent-model"))

    def test_get_company_name(self):
        # Test mapped symbols
        self.assertEqual(sentiment_analyzer.get_company_name("AAPL"), "Apple")
        self.assertEqual(sentiment_analyzer.get_company_name("MSFT"), "Microsoft")
        # Test unmapped symbol returns original ticker
        self.assertEqual(sentiment_analyzer.get_company_name("XYZ"), "XYZ")
        
        # Test mocked yfinance info lookup
        mock_ticker = MagicMock()
        mock_ticker.info = {"longName": "Alibaba Group Holding Limited", "shortName": "Alibaba"}
        self.assertEqual(sentiment_analyzer.get_company_name("BABA", mock_ticker), "Alibaba")
        
        # Test cleaning suffix
        mock_ticker.info = {"longName": "Tesla Inc.", "shortName": "Tesla"}
        self.assertEqual(sentiment_analyzer.get_company_name("TSLA", mock_ticker), "Tesla")

    def test_is_article_related_by_related_tickers(self):
        # Case 1: Ticker in relatedTickers list (at top level)
        item = {"relatedTickers": ["AAPL", "MSFT"]}
        content = {}
        self.assertTrue(sentiment_analyzer.is_article_related(item, content, "AAPL", "Apple"))
        
        # Case 2: Ticker in relatedTickers list of dicts (nested in content)
        item = {}
        content = {"relatedTickers": [{"symbol": "MSFT"}, {"symbol": "TSLA"}]}
        self.assertTrue(sentiment_analyzer.is_article_related(item, content, "TSLA", "Tesla"))

    def test_is_article_related_by_finance_stock_tickers(self):
        # Case 3: Ticker in finance -> stockTickers list of dicts
        item = {"finance": {"stockTickers": [{"symbol": "TSLA"}, {"symbol": "AAPL"}]}}
        content = {}
        self.assertTrue(sentiment_analyzer.is_article_related(item, content, "AAPL", "Apple"))

    def test_is_article_related_by_title_fallback(self):
        # Case 4: No metadata tickers, but ticker is in headline as standalone word
        item = {"title": "New release features strong AAPL gains."}
        content = {}
        self.assertTrue(sentiment_analyzer.is_article_related(item, content, "AAPL", "Apple"))

        # Case 5: Ticker is substring of a word but not a standalone word
        item = {"title": "ATSLAB is an interesting name."}
        content = {}
        self.assertFalse(sentiment_analyzer.is_article_related(item, content, "TSLA", "Tesla"))

        # Case 6: Company name match fallback when other tags exist
        item = {"relatedTickers": ["MSFT"], "title": "Apple launches new device"}
        content = {}
        self.assertTrue(sentiment_analyzer.is_article_related(item, content, "AAPL", "Apple"))

        # Case 7: Return False if no metadata tags and no matching name/ticker in title
        item = {"title": "General market news headline"}
        content = {}
        self.assertFalse(sentiment_analyzer.is_article_related(item, content, "AAPL", "Apple"))

    @patch('yfinance.Ticker')
    def test_fetch_ticker_news_days_back_filter(self, mock_ticker):
        import datetime as dt_test
        now_utc = dt_test.datetime.now(dt_test.timezone.utc)
        
        # Mock articles with different dates relative to today
        mock_news_data = [
            {
                "title": "Microsoft today news",
                "providerPublishTime": int(now_utc.timestamp()), # today
                "publisher": "Reuters",
                "link": "https://example.com",
                "relatedTickers": ["MSFT"]
            },
            {
                "title": "Microsoft yesterday news",
                "providerPublishTime": int((now_utc - dt_test.timedelta(days=1)).timestamp()), # yesterday
                "publisher": "Bloomberg",
                "link": "https://example.com",
                "relatedTickers": ["MSFT"]
            },
            {
                "title": "Microsoft older news",
                "providerPublishTime": int((now_utc - dt_test.timedelta(days=3)).timestamp()), # 3 days ago
                "publisher": "CNBC",
                "link": "https://example.com",
                "relatedTickers": ["MSFT"]
            }
        ]
        
        # Setup the mock instance
        mock_instance = MagicMock()
        mock_instance.news = mock_news_data
        mock_ticker.return_value = mock_instance
        
        # Test pulling only today & yesterday (days_back = 2)
        df_2_days = sentiment_analyzer.fetch_ticker_news(["MSFT"], max_headlines=10, days_back=2)
        self.assertEqual(len(df_2_days), 2)
        self.assertEqual(df_2_days.iloc[0]["Headline"], "Microsoft today news")
        self.assertEqual(df_2_days.iloc[1]["Headline"], "Microsoft yesterday news")
        
        # Test pulling only today (days_back = 1)
        df_1_day = sentiment_analyzer.fetch_ticker_news(["MSFT"], max_headlines=10, days_back=1)
        self.assertEqual(len(df_1_day), 1)
        self.assertEqual(df_1_day.iloc[0]["Headline"], "Microsoft today news")

if __name__ == '__main__':
    unittest.main()
