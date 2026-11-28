import asyncio
import importlib
import json
import logging
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from model_library.base import LLMConfig

from finance_agent.dates import DEFAULT_QUERY_DATE, format_query_date, normalize_query_date
from finance_agent.get_agent import Parameters, build_input, get_agent
from finance_agent.key_rotator import KeyRotator
from finance_agent.prompt import SYSTEM_PROMPT, build_system_prompt
from finance_agent.questions import load_question_jsonl
from finance_agent.tools import EDGARSearch, MAX_END_DATE, PriceHistory, TavilyWebSearch

runner = importlib.import_module('finance_agent.run_agent')
LOGGER = logging.getLogger(__name__)


class DateInputTests(unittest.TestCase):
    def test_default_prompt_is_backward_compatible(self):
        self.assertEqual(build_input('Q')[0].text, SYSTEM_PROMPT)
        self.assertIn('current date is March 01, 2026.', SYSTEM_PROMPT)
        self.assertEqual(MAX_END_DATE, DEFAULT_QUERY_DATE)
        self.assertEqual(build_input('Q')[1].text, 'Question:\nQ')

    def test_dynamic_prompt_changes_date_only(self):
        new = build_system_prompt('2024-02-29')
        self.assertEqual(new, SYSTEM_PROMPT.replace('March 01, 2026', 'February 29, 2024'))
        self.assertEqual(format_query_date('2025-10-09'), 'October 09, 2025')

    def test_invalid_dates_fail_early(self):
        for value in ('2025-02-29', '2025-13-01', '2025-2-01', '', '20251009'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                normalize_query_date(value)
        with self.assertRaises(ValueError):
            Parameters(model_name='test', llm_config=LLMConfig(), query_date='not-a-date')

    def test_jsonl_keeps_text_ids_dates_and_excludes_rubrics_from_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'questions.jsonl'
            p.write_text(json.dumps({'query':'Q\nparagraph 2','query_date':'2025-04-05',
                                     'question_id':'q123','query_id':'original-id',
                                     'rubrics':[{'secret':'do not put in actor input'}]})+'\n')
            records = load_question_jsonl(p, default_query_date='2026-04-30')
            self.assertEqual(records[0].question, 'Q\nparagraph 2')
            self.assertEqual(records[0].question_id, 'q123')
            self.assertEqual(records[0].query_date, '2025-04-05')
            self.assertEqual(records[0].metadata, {'query_id':'original-id'})

    def test_jsonl_fallback_and_duplicate_and_null_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/'q.jsonl'
            p.write_text('{"query":"Q"}\n')
            self.assertEqual(load_question_jsonl(p, '2025-01-01')[0].query_date, '2025-01-01')
            for text in ('{"query":"Q","query_date":null}',
                         '{"query":"Q","query_date":"2025-02-29"}',
                         '{"query":"Q","question_id":"../escape"}',
                         '{"query":"Q","question_id":"q001"}\n{"query":"R","question_id":"q001"}'):
                p.write_text(text+'\n')
                with self.assertRaises(ValueError): load_question_jsonl(p)

    def test_get_agent_wires_all_three_tools_with_same_cutoff(self):
        llm = SimpleNamespace(model_name='offline')
        with tempfile.TemporaryDirectory() as tmp, patch.dict('os.environ', {
            'TAVILY_API_KEYS':'fake', 'SEC_EDGAR_API_KEY':'fake', 'PRICING_DATA_API_KEY':'fake',
        }):
            parameters = Parameters(model_name='offline', llm_config=LLMConfig(),
                                    query_date='2026-04-30', tools=['web_search','edgar_search','price_history'])
            agent = get_agent(parameters, llm=llm, log_dir=Path(tmp))
            for name in parameters.tools:
                self.assertEqual(agent._tools[name].max_end_date, '2026-04-30')
                self.assertIn('2026-04-30', agent._tools[name].parameters['end_date']['description'])


class DateToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_web_search_cutoffs_and_no_shared_schema_mutation(self):
        original = deepcopy(TavilyWebSearch.parameters)
        clients, tools = [], []
        for cutoff in ('2024-09-09','2026-04-30'):
            client = SimpleNamespace(search=AsyncMock(return_value={'results':[]}))
            clients.append(client)
            tools.append(TavilyWebSearch(tavily_api_key='fake', max_end_date=cutoff,
                                         client_factory=lambda api_key,c=client:c))
        await asyncio.gather(*(t._execute_search('query',end_date='2027-01-01') for t in tools))
        self.assertEqual([c.search.call_args.kwargs['end_date'] for c in clients], ['2024-09-09','2026-04-30'])
        self.assertEqual(TavilyWebSearch.parameters, original)
        self.assertIsNot(tools[0].parameters,tools[1].parameters)
        await tools[0]._execute_search('query')
        self.assertEqual(clients[0].search.call_args.kwargs['end_date'], '2024-09-09')

    async def test_edgar_default_and_explicit_dates_use_instance_cutoff(self):
        payloads = []
        class Response:
            async def __aenter__(self): return self
            async def __aexit__(self,*args): pass
            def raise_for_status(self): pass
            async def json(self): return {'filings':[]}
        class Session(Response):
            def post(self,url,**kwargs):
                payloads.append(kwargs['json'])
                return Response()
        tool = EDGARSearch(key_rotator=KeyRotator(['fake']),max_end_date='2025-02-25')
        with patch('finance_agent.tools.aiohttp.ClientSession',Session):
            await tool._execute_search('query')
            await tool._execute_search('query',start_date='2026-01-01',end_date='2026-02-01')
        self.assertEqual(payloads[0]['endDate'], '2025-02-25')
        self.assertEqual(payloads[1]['startDate'], '2025-02-25')
        self.assertEqual(payloads[1]['endDate'], '2025-02-25')
        self.assertEqual(tool.parameters['end_date']['default'], '2025-02-25')
        self.assertEqual(EDGARSearch.parameters['end_date']['default'], DEFAULT_QUERY_DATE)

    async def test_concurrent_price_history_cutoffs(self):
        tools = [PriceHistory(api_key='fake',max_end_date=d) for d in ('2025-04-05','2026-04-30')]
        for tool in tools: tool._fetch=AsyncMock(return_value=[])
        args={'ticker':'AAPL','asset_class':'equity','start_date':'2024-01-01','end_date':'2027-01-01'}
        await asyncio.gather(*(t.execute(args,{},LOGGER) for t in tools))
        self.assertEqual([t._fetch.call_args.args[-1] for t in tools], ['2025-04-05','2026-04-30'])

    async def test_parallel_runner_uses_each_date_and_records_query_ids(self):
        observed=[]
        with tempfile.TemporaryDirectory() as tmp:
            class FakeAgent:
                def __init__(self,p): self.p=p
                async def run(self,input,question_id,**kwargs):
                    observed.append((question_id,self.p.query_date,input[0].text))
                    await asyncio.sleep(0)
                    return SimpleNamespace(success=True,final_error=None,total_turns=1,final_answer='ok',
                                           output_dir=Path(tmp)/question_id,
                                           model_dump=lambda **kwargs:{'final_answer':'ok'})
            with patch.object(runner,'get_agent',side_effect=lambda p,**kw:FakeAgent(p)):
                p=Parameters(model_name='offline',llm_config=LLMConfig())
                results=await runner.run_tests_parallel(['A','B'],2,p,question_ids=['q010','q020'],
                            query_dates=['2024-09-09','2026-04-30'],
                            question_metadata=[{'query_id':'a'},{'query_id':'b'}])
            self.assertEqual([r['query_date'] for r in results],['2024-09-09','2026-04-30'])
            self.assertEqual([r['query_id'] for r in results],['a','b'])
            by_id = {qid: (day, prompt) for qid, day, prompt in observed}
            self.assertEqual(by_id['q010'][0], '2024-09-09')
            self.assertEqual(by_id['q020'][0], '2026-04-30')
            self.assertIn('September 09, 2024',by_id['q010'][1])
            self.assertIn('April 30, 2026',by_id['q020'][1])
            self.assertIsNone(p.query_date)

    async def test_cli_jsonl_auto_detection_and_legacy_txt(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'input.jsonl'
            path.write_text('{"query":"Q","query_date":"2025-06-23","question_id":"q123"}\n')
            for flag in ('--question-file','--question-jsonl'):
                call=AsyncMock()
                with patch.object(runner,'load_dotenv'),patch.object(runner,'run_tests_parallel',call),patch('sys.argv',['run',flag,str(path)]):
                    await runner.main()
                self.assertEqual(call.call_args.kwargs['query_dates'], ['2025-06-23'])
                self.assertEqual(call.call_args.kwargs['question_ids'], ['q123'])
            path=Path(tmp)/'input.txt';path.write_text('q005\tQ\nq020\tR\n')
            call=AsyncMock()
            with patch.object(runner,'load_dotenv'),patch.object(runner,'run_tests_parallel',call),patch('sys.argv',['run','--question-file',str(path),'--query-date','2025-10-09']):
                await runner.main()
            self.assertEqual(call.call_args.kwargs['questions'],['Q','R'])
            self.assertEqual(call.call_args.kwargs['question_ids'],['q005','q020'])
            self.assertEqual(call.call_args.kwargs['parameters'].query_date,'2025-10-09')


if __name__=='__main__': unittest.main()
