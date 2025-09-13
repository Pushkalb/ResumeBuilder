import uuid
from langchain_core.messages import HumanMessage
from langgraph.types import Command
from graph_workflow import create_resume_parser_workflow, show_graph


# Sample resume text for testing
RESUME_TEXT = """

Experience

SENIOR MACHINE LEARNING ENGINEER | GEICO | CALIFORNIA | DECEMBER 2022 – PRESENT

· Projects: Claims Subrogation Workflow Automation, Contention Letter Generation Tool, Virtual Voice Agent for Claim Filing,

Customer Lifetime Value Prediction, Conversational AI Platform, Geico's Gecko Image Generation

· Tech Lead – Claims Subrogation Workflow Automation: Architected an AI-driven claims subrogation system using Playwright RPA, Kafka,

and KEDA on MCP. Designed a single-agent orchestration layer dynamically executing workflows, reducing manual claim processing by 60–

70%.

· Contributor – Contention Letter Generation Tool: Developed an LLM-powered legal document automation system, orchestrating multiple

model calls to extract statutes, accident data, and contextual evidence. Optimized generation throughput by 80%.

· Core Developer – Virtual Voice Agent (VVA) for Claim Filing: Engineered multi-agent conversational workflows with LangGraph on MCP,

coordinating autonomous agents for data collection and claims processing. Integrated LangSmith for observability, enabling context-aware

dialogue management with LLM-based tool orchestration, cutting claim intake time by 35%.

· Implemented RAG pipelines with semantic search and vector databases, grounding answers in policy, claims, and customer data.

· Built and deployed single- and multi-agentic workflows using LangGraph, achieving 88% accuracy in multi-turn conversations and

autonomous task completion.

· Integrated and benchmarked state-of-the-art LLMs (GPT-3.5, GPT-4, GPT-4o, GPT-4o-mini, LLaMA 3.1, Mistral Large 7B) in tool-augmented,

agentic environments.

· Delivered predictive modeling solutions for KPIs such as Premium Estimation (XGBoost Regression), Customer Tenure (Survival Analysis),

and Policy Cancellation (Classification) with SHAP-based interpretability as a part of Customer Lifetime Value.

· Fine-tuned text generation and diffusion-based image models (Stable Diffusion 2, 3.0, SDXL, FLUX-Schnell) for brand-aligned (Geico's

Gecko) multimodal AI outputs.

LEAD DATA SCIENTIST | ASCENDO AI | CALIFORNIA| NOVEMBER 2021 – DECEMBER 2022

· Projects: NLP and NLU In core Language Engine, Sentiment Analysis, Automatic Categorization (Inhouse and BERTopic), Risk and

Failure Detection – Classification, Pattern Matching and Forecasting

· Led NLP/NLU engine development, sentiment analysis, automated text categorization (BERTopic), and risk detection.

· Partnered with clients to translate business challenges into AI/ML solutions, applying both classical NLP (TF-IDF, topic modeling) and

transformer-based architectures.

· Guided teams on feature engineering, algorithm selection, and model deployment best practices.

· Researched and integrated emerging AI architectures, focusing on Generative AI and contextual AI systems.

MACHINE LEARNING ENGINEER | ASCENDO AI | CALIFORNIA | DECEMBER 2019 – NOVEMBER 2021

· Projects: Relevance Search, Unsupervised Text Clustering, AI Bot, Analytics and Insights, Slack App Implementation

· Designed end-to-end ML pipelines for the Ascendo.ai Predictive Service platform.

· Built connectors for Salesforce, Zendesk, and Jira to enable unified data ingestion for predictive modeling.

· Implemented NLP pipelines from TF-IDF to advanced Sentence Transformers (BERT) and Universal Sentence Encoder.

· Delivered PoCs on unsupervised clustering, semantic search, and NLP-powered chatbots.

· Developed custom APIs in Flask with multi-threading and Celery for asynchronous AI workflows.

ASSOCIATE MACHINE LEARNING ENGINEER | SITE 1001 | CALIFORNIA | FEBRUARY 2019 – OCTOBER

2019

· Anomaly Detection: Detection of real time anomalies on univariate and multivariate Time Series data (Sensor data) using Machine Learning

algorithms like STOMP (using Stumpy library), Facebook's Prophet library and Isolation Forests, applying PCA to find out similar patterns -

Data fingerprints -

make sense of multivariate data

· Location Services: Analyzed different datasets (including but not limited to historical building data, Permit data, Parcel data, NFIRS data and

weather data) to extract helpful information and insights about buildings and neighboring locations as a part of Location Services project,

using algorithms like KNN and K-Means

· Natural Language to Database Queries (NLTDB): Modified and updated open-source code - Ln2Sql for Natural language to SQL Query

process and connected the code to RnD databases to use it as an internal service.

· Git link: https://github.com/pushkalbhatia288/Ln2SQL-Modifications.git

SDE INTERN | AMAZON.COM | COLORADO | SEPTEMBER 2018 – NOVEMBER 2018

· Project: Automate Ad Service on Fire Tablets

· Designed, wrote, and tested real software with a group of experienced software development engineers.

· Articulated technical solutions and handled ambiguous and undefined challenges through abstract thinking.

· Automated the manual process of Ad replacement on devices, using technologies like Java (Springs), Vue.js and REST APIs.

· Presented a talk on Machine learning, LDA and Topic modeling to a group of 15 people (2 Teams).

"""


def main():
    """Main function to run the resume builder application."""
    # Create the workflow
    app = create_resume_parser_workflow()

    # Show the graph
    show_graph(app)

    # Create a config for the session
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    # Example interactions
    print("=== Resume Builder Application ===")

    # Initial greeting
    result = app.invoke({
        "messages": [HumanMessage(content="How are you today?")],
        "resume": '',
        "confirmation": ''
    }, config=config)

    print("\n--- Initial Response ---")
    for message in result['messages']:
        message.pretty_print()

    # Parse resume request
    result = app.invoke({
        "messages": [HumanMessage(content="Please parse my resume for me.")],
        "resume": RESUME_TEXT
    }, config=config)

    print("\n--- Resume Parsing Request ---")
    for message in result['messages']:
        message.pretty_print()

    # Simulate user feedback (in a real scenario, this would come from user input)
    result = app.invoke(Command(resume="No, please calculate tenure as total number of days in the position. Please parse again."), config=config)

    print("\n--- User Feedback ---")
    for message in result['messages']:
        message.pretty_print()

    # Another question
    result = app.invoke({
        "messages": [HumanMessage(content="Which words are most impactful in my resume, according to you?")]
    }, config=config)

    print("\n--- Impactful Words Question ---")
    for message in result['messages']:
        message.pretty_print()

    # Final confirmation
    result = app.invoke(Command(resume="yes, that looks correct."), config=config)

    print("\n--- Final Confirmation ---")
    for message in result['messages']:
        message.pretty_print()


if __name__ == "__main__":
    main()
