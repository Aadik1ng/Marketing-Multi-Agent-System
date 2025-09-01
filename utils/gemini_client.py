import google.generativeai as genai
from typing import Dict, Any, Optional, List
import json
import logging
from config import Config

logger = logging.getLogger(__name__)

class GeminiClient:
    """Wrapper for Google Gemini API with marketing-specific optimizations"""
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or Config.GEMINI_API_KEY
        if not self.api_key:
            raise ValueError("Gemini API key is required")
            
        genai.configure(api_key=self.api_key)
        
        # Configure generation settings for marketing tasks
        self.generation_config = genai.types.GenerationConfig(
            temperature=0.7,
            max_output_tokens=4096,
            top_p=0.8,
            top_k=40
        )
        
        # Safety settings
        self.safety_settings = [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
        ]
        
        # Initialize model
        self.model = genai.GenerativeModel(
            model_name="gemini-1.5-flash",
            generation_config=self.generation_config,
            safety_settings=self.safety_settings
        )
        
    def generate_lead_analysis(self, lead_context: Dict[str, Any]) -> Dict[str, Any]:
        """Generate lead analysis and scoring"""
        prompt = f"""
        As a Lead Triage Agent, analyze this lead and provide:
        1. Lead quality score (0-100)
        2. Triage category (Campaign Qualified, Cold Lead, General Inquiry)
        3. Recommended next actions
        4. Risk factors and opportunities
        
        Lead Context:
        {json.dumps(lead_context, indent=2, default=str)}
        
        Respond with valid JSON containing:
        {{
            "lead_score": <0-100>,
            "triage_category": "<category>",
            "confidence": <0-100>,
            "reasoning": "<explanation>",
            "next_actions": ["<action1>", "<action2>"],
            "risk_factors": ["<risk1>", "<risk2>"],
            "opportunities": ["<opp1>", "<opp2>"]
        }}
        """
        
        try:
            response = self.model.generate_content(prompt)
            return self._parse_json_response(response.text)
        except Exception as e:
            logger.error(f"Error in lead analysis: {e}")
            return {"error": str(e)}
    
    def generate_engagement_strategy(self, lead_context: Dict[str, Any], campaign_context: Dict[str, Any]) -> Dict[str, Any]:
        """Generate personalized engagement strategy"""
        prompt = f"""
        As an Engagement Agent, create a personalized outreach strategy for this lead:
        
        Lead Context:
        {json.dumps(lead_context, indent=2, default=str)}
        
        Campaign Context:
        {json.dumps(campaign_context, indent=2, default=str)}
        
        Provide a comprehensive engagement strategy with:
        1. Personalized messaging approach
        2. Optimal channel sequence
        3. Timing recommendations
        4. Content suggestions
        5. A/B testing opportunities
        
        Respond with valid JSON containing:
        {{
            "messaging_approach": {{
                "tone": "<tone>",
                "key_messages": ["<msg1>", "<msg2>"],
                "value_propositions": ["<vp1>", "<vp2>"]
            }},
            "channel_sequence": [
                {{"channel": "<channel>", "timing_hours": <hours>, "content_type": "<type>"}}
            ],
            "personalization_elements": {{
                "industry_specific": ["<element1>"],
                "role_specific": ["<element2>"],
                "company_size_specific": ["<element3>"]
            }},
            "ab_test_suggestions": [
                {{"element": "<element>", "variants": ["<var1>", "<var2>"]}}
            ]
        }}
        """
        
        try:
            response = self.model.generate_content(prompt)
            return self._parse_json_response(response.text)
        except Exception as e:
            logger.error(f"Error in engagement strategy: {e}")
            return {"error": str(e)}
    
    def generate_campaign_optimization(self, campaign_context: Dict[str, Any], performance_data: Dict[str, Any]) -> Dict[str, Any]:
        """Generate campaign optimization recommendations"""
        prompt = f"""
        As a Campaign Optimization Agent, analyze this campaign performance and provide optimization recommendations:
        
        Campaign Context:
        {json.dumps(campaign_context, indent=2, default=str)}
        
        Performance Data:
        {json.dumps(performance_data, indent=2, default=str)}
        
        Provide detailed optimization analysis with:
        1. Performance assessment
        2. Specific optimization recommendations
        3. Budget reallocation suggestions
        4. Audience targeting adjustments
        5. Creative optimization opportunities
        
        Respond with valid JSON containing:
        {{
            "performance_assessment": {{
                "overall_score": <0-100>,
                "key_metrics": {{
                    "ctr": {{"current": <value>, "benchmark": <value>, "status": "<above/below/at>"}},
                    "cpl": {{"current": <value>, "benchmark": <value>, "status": "<above/below/at>"}},
                    "roas": {{"current": <value>, "benchmark": <value>, "status": "<above/below/at>"}}
                }},
                "trending": "<improving/declining/stable>"
            }},
            "optimization_recommendations": [
                {{
                    "category": "<category>",
                    "recommendation": "<recommendation>",
                    "expected_impact": "<impact>",
                    "implementation_effort": "<low/medium/high>",
                    "priority": "<high/medium/low>"
                }}
            ],
            "budget_reallocation": {{
                "current_distribution": {{"channel1": <percentage>}},
                "recommended_distribution": {{"channel1": <percentage>}},
                "rationale": "<explanation>"
            }},
            "audience_adjustments": [
                {{
                    "segment": "<segment>",
                    "action": "<include/exclude/adjust>",
                    "reasoning": "<reasoning>"
                }}
            ]
        }}
        """
        
        try:
            response = self.model.generate_content(prompt)
            return self._parse_json_response(response.text)
        except Exception as e:
            logger.error(f"Error in campaign optimization: {e}")
            return {"error": str(e)}
    
    def generate_memory_consolidation(self, memory_data: List[Dict[str, Any]], memory_type: str) -> Dict[str, Any]:
        """Generate memory consolidation insights"""
        prompt = f"""
        As a Memory Consolidation Agent, analyze this {memory_type} memory data and provide insights:
        
        Memory Data:
        {json.dumps(memory_data, indent=2, default=str)}
        
        Extract patterns, insights, and consolidation recommendations for improving future decision-making.
        
        Respond with valid JSON containing:
        {{
            "patterns_identified": [
                {{"pattern": "<pattern>", "frequency": <count>, "success_rate": <0-1>}}
            ],
            "key_insights": ["<insight1>", "<insight2>"],
            "consolidation_recommendations": [
                {{"action": "<action>", "reasoning": "<reasoning>", "priority": "<high/medium/low>"}}
            ],
            "memory_optimization": {{
                "keep": ["<important_elements>"],
                "archive": ["<less_important_elements>"],
                "discard": ["<obsolete_elements>"]
            }}
        }}
        """
        
        try:
            response = self.model.generate_content(prompt)
            return self._parse_json_response(response.text)
        except Exception as e:
            logger.error(f"Error in memory consolidation: {e}")
            return {"error": str(e)}
    
    def generate_semantic_reasoning(self, query: str, kg_context: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate semantic reasoning using knowledge graph"""
        prompt = f"""
        Using the knowledge graph context, provide intelligent reasoning for this query:
        
        Query: {query}
        
        Knowledge Graph Context:
        {json.dumps(kg_context, indent=2, default=str)}
        
        Provide reasoning that leverages the relationships and weights in the knowledge graph.
        
        Respond with valid JSON containing:
        {{
            "reasoning": "<detailed_reasoning>",
            "relevant_relationships": [
                {{"subject": "<s>", "predicate": "<p>", "object": "<o>", "relevance": <0-1>}}
            ],
            "recommendations": ["<rec1>", "<rec2>"],
            "confidence": <0-100>
        }}
        """
        
        try:
            response = self.model.generate_content(prompt)
            return self._parse_json_response(response.text)
        except Exception as e:
            logger.error(f"Error in semantic reasoning: {e}")
            return {"error": str(e)}
    
    def _parse_json_response(self, response_text: str) -> Dict[str, Any]:
        """Parse JSON response from Gemini with error handling"""
        try:
            # Clean the response text
            response_text = response_text.strip()
            if response_text.startswith("```json"):
                response_text = response_text[7:]
            if response_text.endswith("```"):
                response_text = response_text[:-3]
            response_text = response_text.strip()
            
            return json.loads(response_text)
        except json.JSONDecodeError as e:
            logger.error(f"JSON parsing error: {e}")
            logger.error(f"Raw response: {response_text}")
            return {
                "error": "Failed to parse JSON response",
                "raw_response": response_text
            }
    
    def chat_completion(self, messages: List[Dict[str, str]], system_prompt: Optional[str] = None) -> str:
        """Generic chat completion for agent communication"""
        try:
            conversation_text = ""
            if system_prompt:
                conversation_text += f"System: {system_prompt}\n\n"
            
            for message in messages:
                role = message.get("role", "user")
                content = message.get("content", "")
                conversation_text += f"{role.capitalize()}: {content}\n"
            
            response = self.model.generate_content(conversation_text)
            return response.text
        except Exception as e:
            logger.error(f"Error in chat completion: {e}")
            return f"Error: {str(e)}"