from langchain.tools import tool
from langchain_core.messages import AIMessage
from models import AllExperiences
from llm_setup import create_experience_parser_llm


@tool
def parse_resume(resume: str, h_input: str) -> tuple[AllExperiences, AIMessage]:
    """Give a person's resume, the tool parses the resume to give out particular fields.

    Input: {resume: Resume Text, h_input: human_input}
    """
    print("Control in parse resume tool. Now calling experience_parser_llm")
    experience_parser_llm = create_experience_parser_llm()
    output = experience_parser_llm.invoke({"h_input": h_input, "resume": resume})
    print("OUTPUT from experience_parser_llm: ", output)

    # Format the experiences for display
    formatted_experiences = "Here are the parsed experiences from your resume:\n\n"
    for i, exp in enumerate(output.experiences, 1):
        formatted_experiences += f"{i}. **{exp.title}**\n"
        formatted_experiences += f"   Company: {exp.company}\n"
        formatted_experiences += f"   Location: {exp.location}\n"
        formatted_experiences += f"   Tenure: {exp.tenure}\n\n"

    ai_message = AIMessage(content=f"Resume parsed for experiences. Please take a look and confirm if this is good. Please note: If you agree, confirm with a 'yes', else give your feedback. \n " + formatted_experiences)

    return output, ai_message
