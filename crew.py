"""
CrewAI Document Analysis Crew Module

Implements a multi-agent crew for complex document analysis tasks.
Requires an LLM API key (OpenAI or Google) for the agents.
Falls back gracefully to standard RAG chain when no API key is available.
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)


class DocumentAnalysisCrew:
    """
    CrewAI-based multi-agent document analysis system.

    Agents:
    - Researcher: Retrieves and analyzes document chunks
    - Writer: Synthesizes findings into coherent answers
    - Reviewer: Fact-checks against source documents

    Requires an API key for OpenAI or Google. Falls back to standard
    single-agent RAG chain if no key is available.
    """

    def __init__(
        self,
        retriever=None,
        api_key: str | None = None,
        llm_backend: str = "openai",
        model_name: str | None = None,
    ):
        """
        Initialize the Document Analysis Crew.

        Args:
            retriever: DocumentRetriever instance for chunk retrieval.
            api_key: API key for the LLM backend.
            llm_backend: 'openai' or 'google'.
            model_name: Model name override.
        """
        self.retriever = retriever
        self.api_key = api_key
        self.llm_backend = llm_backend
        self.model_name = model_name
        self._crew = None
        self._is_available = False

        if api_key:
            try:
                self._setup_crew()
                self._is_available = True
                logger.info("CrewAI initialized successfully with %s backend", llm_backend)
            except Exception as e:
                logger.warning("CrewAI setup failed: %s. Falling back to standard RAG.", e)
                self._is_available = False
        else:
            logger.info("No API key provided. CrewAI disabled; using standard RAG fallback.")

    @property
    def is_available(self) -> bool:
        """Check if CrewAI is available and configured."""
        return self._is_available

    def _setup_crew(self):
        """Set up the CrewAI agents and crew."""
        from crewai import Agent, Task, Crew, Process

        # Configure LLM
        if self.llm_backend == "openai":
            import os
            os.environ["OPENAI_API_KEY"] = self.api_key or ""
            llm_model = self.model_name or "gpt-3.5-turbo"
        elif self.llm_backend == "google":
            import os
            os.environ["GOOGLE_API_KEY"] = self.api_key or ""
            llm_model = self.model_name or "gemini/gemini-1.5-flash"
        else:
            raise ValueError(f"Unsupported LLM backend for CrewAI: {self.llm_backend}")

        # Define Agents
        self._researcher = Agent(
            role="Document Researcher",
            goal="Find the most relevant information from the uploaded documents "
                 "to answer the user's question accurately.",
            backstory="You are an expert researcher skilled at analyzing large "
                      "document collections. You excel at identifying the most "
                      "pertinent sections and extracting key information.",
            verbose=False,
            allow_delegation=False,
            llm=llm_model,
        )

        self._writer = Agent(
            role="Technical Writer",
            goal="Synthesize the research findings into a clear, comprehensive, "
                 "and well-structured answer.",
            backstory="You are a skilled technical writer who excels at taking "
                      "complex research findings and presenting them in a clear, "
                      "accessible format with proper citations.",
            verbose=False,
            allow_delegation=False,
            llm=llm_model,
        )

        self._reviewer = Agent(
            role="Fact Checker",
            goal="Verify that the written answer is accurate and fully grounded "
                 "in the source documents. Flag any unsupported claims.",
            backstory="You are a meticulous fact-checker who ensures every claim "
                      "in the answer can be traced back to the source documents. "
                      "You never let unsupported statements pass.",
            verbose=False,
            allow_delegation=False,
            llm=llm_model,
        )

        logger.info("CrewAI agents created successfully.")

    def query(self, question: str, context: str) -> dict[str, Any]:
        """
        Run the multi-agent crew to answer a question.

        Args:
            question: User's question.
            context: Retrieved document context.

        Returns:
            Dict with 'answer', 'crew_output', 'agents_used'.
        """
        if not self._is_available:
            return {
                "answer": "CrewAI is not available. Please provide an API key.",
                "crew_output": None,
                "agents_used": [],
            }

        try:
            from crewai import Task, Crew, Process

            # Define Tasks
            research_task = Task(
                description=f"""Analyze the following document context to find information 
                relevant to the question: "{question}"
                
                Document Context:
                {context}
                
                Identify the most relevant sections and extract key facts.""",
                expected_output="A structured analysis of relevant findings from the documents.",
                agent=self._researcher,
            )

            writing_task = Task(
                description=f"""Based on the research findings, write a comprehensive answer 
                to the question: "{question}"
                
                Include citations referencing source documents where applicable.
                Make the answer clear, concise, and well-organized.""",
                expected_output="A well-written answer with citations to source documents.",
                agent=self._writer,
            )

            review_task = Task(
                description=f"""Review the written answer for accuracy against the original 
                document context:
                
                Document Context:
                {context}
                
                Verify that all claims are supported by the source documents.
                If any claims are unsupported, flag them and suggest corrections.""",
                expected_output="A fact-checked, verified final answer.",
                agent=self._reviewer,
            )

            # Create and run the crew
            crew = Crew(
                agents=[self._researcher, self._writer, self._reviewer],
                tasks=[research_task, writing_task, review_task],
                process=Process.sequential,
                verbose=False,
            )

            result = crew.kickoff()

            return {
                "answer": str(result),
                "crew_output": result,
                "agents_used": ["Researcher", "Writer", "Reviewer"],
            }

        except Exception as e:
            logger.error("CrewAI execution failed: %s", e)
            return {
                "answer": f"CrewAI encountered an error: {str(e)}",
                "crew_output": None,
                "agents_used": [],
            }

    def get_info(self) -> dict[str, Any]:
        """Return crew configuration info."""
        return {
            "available": self._is_available,
            "backend": self.llm_backend,
            "agents": ["Researcher", "Writer", "Reviewer"] if self._is_available else [],
        }
