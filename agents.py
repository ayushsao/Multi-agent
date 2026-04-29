from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from tools import web_search , scrape_url 
import os
from dotenv import load_dotenv

load_dotenv()

# model setup
def _build_llm() -> ChatOpenAI:
    """Build an LLM client from environment variables.

    Supported providers:
    - Groq via `GROQ_API_KEY` (or `OPENAI_API_KEY` starting with `gsk_`)
    - Grok/xAI via `GROK_API_KEY` (or `XAI_API_KEY`)
    - OpenAI via `OPENAI_API_KEY`
    """
    groq_api_key = os.getenv("GROQ_API_KEY")
    grok_api_key = os.getenv("GROK_API_KEY") or os.getenv("XAI_API_KEY")
    openai_api_key = os.getenv("OPENAI_API_KEY")

    # Auto-detect common misconfiguration where a Groq key is placed in OPENAI_API_KEY.
    if not groq_api_key and openai_api_key and openai_api_key.startswith("gsk_"):
        groq_api_key = openai_api_key
        openai_api_key = None

    if groq_api_key:
        return ChatOpenAI(
            model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            temperature=0,
            api_key=groq_api_key,
            base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
        )

    if grok_api_key:
        return ChatOpenAI(
            model=os.getenv("GROK_MODEL", "grok-2-latest"),
            temperature=0,
            api_key=grok_api_key,
            base_url=os.getenv("GROK_BASE_URL", os.getenv("XAI_BASE_URL", "https://api.x.ai/v1")),
        )

    if openai_api_key:
        return ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=0,
            api_key=openai_api_key,
        )

    raise ValueError(
        "No LLM API key found. Set GROQ_API_KEY for Groq, GROK_API_KEY/XAI_API_KEY for Grok, "
        "or OPENAI_API_KEY for OpenAI."
    )


llm = _build_llm()


#1st agent 
def build_search_agent():
    return create_agent(
        model = llm,
        tools= [web_search]
    )

#2nd agent 

def build_reader_agent():
    return create_agent(
        model = llm,
        tools = [scrape_url]
    )


#writer chain 

writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert research writer. Write clear, structured and insightful reports."),
    ("human", """Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

Be detailed, factual and professional."""),
])

writer_chain = writer_prompt | llm | StrOutputParser()

#critic_chain 

critic_prompt = ChatPromptTemplate.from_messages([
     ("system", "You are a sharp and constructive research critic. Be honest and specific."),
    ("human", """Review the research report below and evaluate it strictly.

Report:
{report}

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
..."""),
])

critic_chain = critic_prompt | llm | StrOutputParser()

