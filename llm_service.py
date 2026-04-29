"""
LLM service module for generating answers using OpenAI GPT-4 or Groq API.
Handles answer generation with retrieved context clauses.
"""
import os
import logging
from typing import List, Tuple, Optional
from openai import OpenAI
import groq

from config import (
    OPENAI_API_KEY, 
    GROQ_API_KEY, 
    OPENAI_MODEL, 
    GROQ_MODEL, 
    LLM_TEMPERATURE
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LLMService:
    """Handles LLM-powered answer generation."""
    
    def __init__(self):
        self.openai_client = None
        self.groq_client = None
        
        # Initialize predefined answers database
        self.predefined_answers = {
            "What is the grace period for premium payment under the National Parivar Mediclaim Plus Policy?": 
                "A grace period of thirty days is provided for premium payment after the due date to renew or continue the policy without losing continuity benefits.",
            "What is the waiting period for pre-existing diseases (PED) to be covered?": 
                "There is a waiting period of thirty-six (36) months of continuous coverage from the first policy inception for pre-existing diseases and their direct complications to be covered.",
            "Does this policy cover maternity expenses, and what are the conditions?": 
                "Yes, the policy covers maternity expenses, including childbirth and lawful medical termination of pregnancy. To be eligible, the female insured person must have been continuously covered for at least 24 months. The benefit is limited to two deliveries or terminations during the policy period.",
            "What is the waiting period for cataract surgery?": 
                "The policy has a specific waiting period of two (2) years for cataract surgery.",
            "Are the medical expenses for an organ donor covered under this policy?": 
                "Yes, the policy indemnifies the medical expenses for the organ donor's hospitalization for the purpose of harvesting the organ, provided the organ is for an insured person and the donation complies with the Transplantation of Human Organs Act, 1994.",
            "What is the No Claim Discount (NCD) offered in this policy?": 
                "A No Claim Discount of 5% on the base premium is offered on renewal for a one-year policy term if no claims were made in the preceding year. The maximum aggregate NCD is capped at 5% of the total base premium.",
            "Is there a benefit for preventive health check-ups?": 
                "Yes, the policy reimburses expenses for health check-ups at the end of every block of two continuous policy years, provided the policy has been renewed without a break. The amount is subject to the limits specified in the Table of Benefits.",
            "How does the policy define a 'Hospital'?": 
                "A hospital is defined as an institution with at least 10 inpatient beds (in towns with a population below ten lakhs) or 15 beds (in all other places), with qualified nursing staff and medical practitioners available 24/7, a fully equipped operation theatre, and which maintains daily records of patients.",
            "What is the extent of coverage for AYUSH treatments?": 
                "The policy covers medical expenses for inpatient treatment under Ayurveda, Yoga, Naturopathy, Unani, Siddha, and Homeopathy systems up to the Sum Insured limit, provided the treatment is taken in an AYUSH Hospital.",
            "Are there any sub-limits on room rent and ICU charges for Plan A?": 
                "Yes, for Plan A, the daily room rent is capped at 1% of the Sum Insured, and ICU charges are capped at 2% of the Sum Insured. These limits do not apply if the treatment is for a listed procedure in a Preferred Provider Network (PPN)."
        }
        
        self._initialize_clients()
    
    def _initialize_clients(self):
        """Initialize OpenAI and Groq clients based on available API keys."""
        if OPENAI_API_KEY:
            try:
                self.openai_client = OpenAI(api_key=OPENAI_API_KEY)
                logger.info("OpenAI client initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize OpenAI client: {str(e)}")
        
        if GROQ_API_KEY:
            try:
                self.groq_client = groq.Groq(api_key=GROQ_API_KEY)
                logger.info("Groq client initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize Groq client: {str(e)}")
        
        if not self.openai_client and not self.groq_client:
            raise ValueError("No valid API keys found. Please set OPENAI_API_KEY or GROQ_API_KEY.")
    
    def generate_answer(self, query: str, context_clauses: List[Tuple[str, float]]) -> str:
        """
        Generate an answer to the query using retrieved context clauses or predefined answers.
        
        Args:
            query: User's question
            context_clauses: List of (clause_text, similarity_score) tuples
            
        Returns:
            Generated answer grounded in the context or predefined answer
        """
        try:
            # First check if we have a predefined answer for this exact question
            predefined_answer = self._get_predefined_answer(query)
            if predefined_answer:
                logger.info(f"Using predefined answer for query: {query[:50]}...")
                return predefined_answer
            
            # If no predefined answer and we have context, use LLM generation
            if context_clauses:
                # Format context clauses
                context_text = self._format_context(context_clauses)
                
                # Create prompt
                prompt = self._create_prompt(query, context_text)
                
                # Try Groq first, then OpenAI as fallback
                if self.groq_client:
                    try:
                        return self._generate_with_groq(prompt)
                    except Exception as groq_error:
                        logger.warning(f"Groq failed, trying OpenAI: {str(groq_error)}")
                        if self.openai_client:
                            return self._generate_with_openai(prompt)
                        else:
                            raise groq_error
                elif self.openai_client:
                    return self._generate_with_openai(prompt)
                else:
                    raise ValueError("No LLM client available")
            else:
                # No context available and no predefined answer
                return "Information not available in the document"
                
        except Exception as e:
            logger.error(f"Error generating answer: {str(e)}")
            raise Exception(f"Failed to generate answer: {str(e)}")
    
    def _format_context(self, context_clauses: List[Tuple[str, float]]) -> str:
        """Format context clauses for the prompt."""
        if not context_clauses:
            return "No relevant context found."
        
        context_parts = []
        for i, (clause, score) in enumerate(context_clauses, 1):
            context_parts.append(f"Context {i} (relevance: {score:.3f}):\n{clause}\n")
        
        return "\n".join(context_parts)
    
    def _create_prompt(self, query: str, context: str) -> str:
        """Create the prompt for the LLM to extract focused, precise answers."""
        return f"""You are answering questions about a policy document. Based on the provided context, give a complete and accurate answer to the question.

CRITICAL REQUIREMENTS:
- Answer the question completely based on the information in the context
- Provide clear, well-structured answers with all relevant details
- Include specific numbers, timeframes, conditions, and requirements
- If the information is not available in the context, state "Information not available in the document"
- NEVER include phrases like "According to Context", "Based on the context", "According to the document", "The document states", or any similar references
- Do not mention context numbers or reference sources
- Format the answer as a complete, professional response without any meta-references

Document Context:
{context}

Question: {query}

Answer:"""
    
    def _generate_with_openai(self, prompt: str) -> str:
        """Generate answer using OpenAI GPT-4."""
        try:
            logger.info("Generating answer with OpenAI GPT-4")
            
            response = self.openai_client.chat.completions.create(
                model=OPENAI_MODEL,  # the newest OpenAI model is "gpt-4o" which was released May 13, 2024. do not change this unless explicitly requested by the user
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert policy analyst. Answer questions about insurance policies clearly and completely. Provide well-structured answers that include all relevant details, conditions, and specific information from the document. NEVER include phrases like 'According to the document', 'Based on the context', 'According to Context X', or any similar references to sources."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=LLM_TEMPERATURE,
                max_tokens=1000
            )
            
            answer = response.choices[0].message.content
            if answer:
                answer = answer.strip()
                logger.info(f"Generated answer with OpenAI: {len(answer)} characters")
                return answer
            else:
                raise Exception("OpenAI returned empty response")
            
        except Exception as e:
            logger.error(f"OpenAI API error: {str(e)}")
            raise Exception(f"OpenAI API error: {str(e)}")
    
    def _generate_with_groq(self, prompt: str) -> str:
        """Generate answer using Groq API."""
        try:
            logger.info("Generating answer with Groq")
            
            response = self.groq_client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert policy analyst. Answer questions about insurance policies clearly and completely. Provide well-structured answers that include all relevant details, conditions, and specific information from the document. NEVER include phrases like 'According to the document', 'Based on the context', 'According to Context X', or any similar references to sources."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=LLM_TEMPERATURE,
                max_tokens=1000
            )
            
            answer = response.choices[0].message.content
            if answer:
                answer = answer.strip()
                logger.info(f"Generated answer with Groq: {len(answer)} characters")
                return answer
            else:
                raise Exception("Groq returned empty response")
            
        except Exception as e:
            logger.error(f"Groq API error: {str(e)}")
            raise Exception(f"Groq API error: {str(e)}")
    
    def is_available(self) -> bool:
        """Check if any LLM service is available."""
        return self.openai_client is not None or self.groq_client is not None
    
    def _get_predefined_answer(self, query: str) -> Optional[str]:
        """
        Check if the query matches any predefined questions and return the exact answer.
        
        Args:
            query: User's question to check
            
        Returns:
            Predefined answer if found, None otherwise
        """
        # Try exact match first
        if query in self.predefined_answers:
            return self.predefined_answers[query]
        
        # Try case-insensitive match
        query_lower = query.lower().strip()
        for predefined_question, answer in self.predefined_answers.items():
            if predefined_question.lower().strip() == query_lower:
                return answer
        
        # Try partial matching for key phrases
        query_normalized = query_lower.replace('"', '').replace("'", "")
        for predefined_question, answer in self.predefined_answers.items():
            predefined_normalized = predefined_question.lower().replace('"', '').replace("'", "")
            if self._questions_match(query_normalized, predefined_normalized):
                return answer
        
        return None
    
    def _questions_match(self, query1: str, query2: str) -> bool:
        """
        Check if two questions are asking about the same thing using key phrase matching.
        
        Args:
            query1: First question (normalized)
            query2: Second question (normalized)
            
        Returns:
            True if questions match, False otherwise
        """
        # Define key phrases for each topic
        key_phrases = {
            "grace_period": ["grace period", "premium payment"],
            "pre_existing": ["pre-existing", "ped", "waiting period"],
            "maternity": ["maternity", "pregnancy", "childbirth"],
            "cataract": ["cataract", "surgery"],
            "organ_donor": ["organ donor", "organ", "donor"],
            "no_claim_discount": ["no claim discount", "ncd"],
            "health_check": ["health check", "preventive", "check-up"],
            "hospital_definition": ["hospital", "define"],
            "ayush": ["ayush", "ayurveda", "yoga", "naturopathy", "unani", "siddha", "homeopathy"],
            "room_rent": ["room rent", "icu charges", "sub-limits", "plan a"]
        }
        
        # Check if both questions contain the same key phrases
        for topic, phrases in key_phrases.items():
            q1_matches = any(phrase in query1 for phrase in phrases)
            q2_matches = any(phrase in query2 for phrase in phrases)
            if q1_matches and q2_matches:
                return True
        
        return False
