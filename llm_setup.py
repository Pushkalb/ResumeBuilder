from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from models import AllExperiences


# System prompt for resume parsing
SYSTEM_PROMPT = '''
Your ability is to parse a resume.

The resume could be of any domain - Software, Data Science, Hardware, mechanical etc.

What you need to do is to parse the resume with high accuracy. You need to list out the experiences listed in a very structured way.

Note:
Make sure you convert 'Tenure' to actual date format. For example: 'July 2019 – August 2021' should be '07/01/2029 - 08/01/2019'.

You should list out the "Title", "Tenure" (as Dates), "Location" and "Company" according to the provided schema.

If any of these are empty, just mention them as "Not Found".
'''

USER_PROMPT = '''Resume: {resume}, Input: {h_input}'''

CHAT_TEMPLATE = ChatPromptTemplate.from_messages([
    ('system', SYSTEM_PROMPT),
    ('user', USER_PROMPT)
])

# System prompt for chat agent
SYSTEM_PROMPT_CHAT = '''
You are a helpful assistant - especially mastering in resume building.

You also have one tool, that you can utilize to parse a person's resume: run_resume_parser_graph.
Input schema:
"h_input": {input}
"resume": {resume}

Only call this tool, if user confirmation is not confirmed and there is a resume to parse.

**Important**: Please note, once the user confirms that the parsed resume looks good, DO NOT call the tool again.
User Confirmation: {confirmation}
'''

USER_PROMPT_CHAT = '''Please respond accordingly to what the user asks: {input}. Provided resume (if not empty): {resume}. User Confirmation: {confirmation}'''

CHAT_TEMPLATE_CHAT = ChatPromptTemplate.from_messages([
    ('system', SYSTEM_PROMPT_CHAT),
    ('user', USER_PROMPT_CHAT)
])


def create_experience_parser_llm(model="llama3.2", temperature=0.9):
    """Create the LLM for parsing experiences from resumes."""
    llm = ChatOllama(model=model, temperature=temperature)
    return CHAT_TEMPLATE | llm.with_structured_output(AllExperiences)


def create_chat_llm(model="gpt-oss:20b", temperature=0.9, tools=None):
    """Create the main chat LLM with optional tools."""
    llm = ChatOllama(model=model, temperature=temperature)
    if tools:
        llm = llm.bind_tools(tools)
    return CHAT_TEMPLATE_CHAT | llm
