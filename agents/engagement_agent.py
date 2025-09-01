from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import logging
from enum import Enum

from agents.base_agent import BaseAgent, AgentType, AgentState, MessageType
from utils.data_loader import DataLoader
from utils.gemini_client import GeminiClient
from memory.memory_system import AdaptiveMemorySystem
from config import Config

logger = logging.getLogger(__name__)

class EngagementState(Enum):
    """Engagement workflow states"""
    INITIAL_OUTREACH = "initial_outreach"
    NURTURING = "nurturing"
    FOLLOW_UP = "follow_up"
    QUALIFIED = "qualified"
    UNRESPONSIVE = "unresponsive"
    CONVERTED = "converted"

class CommunicationChannel(Enum):
    """Available communication channels"""
    EMAIL = "Email"
    SMS = "SMS"
    CALL = "Call"
    SOCIAL = "Social"
    WEB = "Web"
    ADS = "Ads"

class EngagementAgent(BaseAgent):
    """
    Engagement Agent: Personalized outreach orchestration and nurturing campaign management
    
    Core Responsibilities:
    - Generate personalized outreach sequences
    - Leverage A/B variant data for optimization
    - Utilize semantic knowledge graph for contextual content
    - Maintain conversation continuity across channels
    - Implement dynamic nurturing workflows
    """
    
    def __init__(
        self,
        agent_id: str,
        data_loader: DataLoader,
        gemini_client: GeminiClient,
        memory_system: AdaptiveMemorySystem
    ):
        super().__init__(
            agent_id=agent_id,
            agent_type=AgentType.ENGAGEMENT,
            data_loader=data_loader,
            gemini_client=gemini_client,
            memory_system=memory_system
        )
        
        # Engagement-specific configuration
        self.max_outreach_attempts = 5
        self.nurturing_cycle_days = 7
        self.response_timeout_hours = 48
        
        # A/B testing and content optimization
        self.ab_variants = {}
        self.content_templates = {}
        self.channel_preferences = {}
        
        # Load engagement data and initialize
        self._initialize_engagement_data()
        
        self.logger.info("Engagement Agent initialized successfully")
    
    def _initialize_engagement_data(self):
        """Initialize engagement-specific data and configurations"""
        try:
            # Load A/B variants for personalization
            ab_variants_df = self.data_loader.get_ab_variants_data()
            for _, variant in ab_variants_df.iterrows():
                campaign_id = variant['campaign_id']
                if campaign_id not in self.ab_variants:
                    self.ab_variants[campaign_id] = {}
                
                channel = variant['channel']
                if channel not in self.ab_variants[campaign_id]:
                    self.ab_variants[campaign_id][channel] = []
                
                self.ab_variants[campaign_id][channel].append({
                    'variant_id': variant['variant_id'],
                    'creative_type': variant['creative_type'],
                    'subject_line': variant.get('subject_line'),
                    'call_to_action': variant.get('call_to_action'),
                    'tone': variant.get('tone'),
                    'length_words': variant.get('length_words', 0)
                })
            
            # Analyze historical engagement patterns
            self._analyze_engagement_patterns()
            
            self.logger.info(f"Loaded {len(self.ab_variants)} campaign variants for personalization")
            
        except Exception as e:
            self.logger.error(f"Error initializing engagement data: {e}")
    
    def _analyze_engagement_patterns(self):
        """Analyze historical patterns for engagement optimization"""
        try:
            interactions_df = self.data_loader.get_interactions_data()
            
            # Channel effectiveness by outcome
            channel_effectiveness = {}
            for channel in CommunicationChannel:
                channel_data = interactions_df[interactions_df['channel'] == channel.value]
                if len(channel_data) > 0:
                    positive_rate = len(channel_data[channel_data['outcome'] == 'positive']) / len(channel_data)
                    response_rate = len(channel_data[channel_data['outcome'].notna()]) / len(channel_data)
                    
                    channel_effectiveness[channel.value] = {
                        'positive_rate': positive_rate,
                        'response_rate': response_rate,
                        'total_interactions': len(channel_data)
                    }
            
            self.channel_preferences = channel_effectiveness
            
            # Time-based engagement patterns
            interactions_df['hour'] = pd.to_datetime(interactions_df['timestamp']).dt.hour
            interactions_df['day_of_week'] = pd.to_datetime(interactions_df['timestamp']).dt.day_of_week
            
            # Store patterns for optimization
            self.engagement_patterns = {
                'best_hours': interactions_df.groupby('hour')['outcome'].apply(
                    lambda x: (x == 'positive').mean()
                ).nlargest(3).index.tolist(),
                'best_days': interactions_df.groupby('day_of_week')['outcome'].apply(
                    lambda x: (x == 'positive').mean()
                ).nlargest(3).index.tolist()
            }
            
        except Exception as e:
            self.logger.error(f"Error analyzing engagement patterns: {e}")
    
    async def process_lead(self, lead_id: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Core engagement processing: create personalized outreach strategy
        """
        try:
            await self.update_state(AgentState.PROCESSING)
            
            self.logger.info(f"Processing engagement for lead: {lead_id}")
            
            # Get comprehensive context
            lead_context = self.data_loader.get_lead_context(lead_id)
            memory_context = self.memory_system.get_comprehensive_context(lead_id)
            
            if not lead_context.get('lead_info'):
                raise ValueError(f"Lead {lead_id} not found in dataset")
            
            # Determine current engagement state
            engagement_state = await self._determine_engagement_state(lead_context, context)
            
            # Create personalized engagement strategy
            strategy = await self._create_engagement_strategy(
                lead_context, memory_context, engagement_state, context
            )
            
            # Generate AI-powered personalization
            ai_strategy = self.gemini_client.generate_engagement_strategy(
                lead_context, 
                self._get_campaign_context(lead_context)
            )
            
            # Combine rule-based and AI strategies
            final_strategy = await self._combine_strategies(strategy, ai_strategy)
            
            # Execute immediate actions if required
            execution_result = await self._execute_engagement_actions(
                lead_id, final_strategy, engagement_state
            )
            
            # Update memory with engagement plan
            await self._update_engagement_memory(lead_id, final_strategy, engagement_state)
            
            # Record successful engagement pattern
            if execution_result.get('success', False):
                await self._record_engagement_pattern(lead_id, final_strategy, engagement_state)
            
            await self.update_state(AgentState.IDLE)
            
            result = {
                **final_strategy,
                'engagement_state': engagement_state.value,
                'execution_result': execution_result,
                'processed_by': self.agent_id,
                'processed_at': datetime.now(),
                'lead_id': lead_id,
                'success': True
            }
            
            self.logger.info(f"Engagement strategy created for lead {lead_id}: {engagement_state.value}")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error processing engagement for lead {lead_id}: {e}")
            await self.update_state(AgentState.ERROR)
            
            return {
                'error': str(e),
                'lead_id': lead_id,
                'processed_by': self.agent_id,
                'processed_at': datetime.now(),
                'success': False
            }
    
    async def _determine_engagement_state(
        self, 
        lead_context: Dict[str, Any], 
        agent_context: Dict[str, Any]
    ) -> EngagementState:
        """Determine current engagement state based on lead history"""
        
        try:
            lead_info = lead_context['lead_info']
            interactions = lead_context.get('interactions', [])
            conversions = lead_context.get('conversions', [])
            
            # Check if converted
            if conversions:
                return EngagementState.CONVERTED
            
            # Check lead status and triage category from agent context
            triage_category = agent_context.get('triage_category', lead_info.get('triage_category'))
            lead_score = agent_context.get('lead_score', lead_info.get('lead_score', 0))
            
            # High-quality leads get immediate outreach
            if triage_category == "Campaign Qualified" and lead_score >= 70:
                if len(interactions) == 0:
                    return EngagementState.INITIAL_OUTREACH
                elif self._has_recent_positive_interaction(interactions):
                    return EngagementState.QUALIFIED
                else:
                    return EngagementState.FOLLOW_UP
            
            # Medium-quality leads go to nurturing
            elif triage_category == "General Inquiry":
                if len(interactions) == 0:
                    return EngagementState.INITIAL_OUTREACH
                elif self._is_actively_engaging(interactions):
                    return EngagementState.NURTURING
                else:
                    return EngagementState.FOLLOW_UP
            
            # Cold leads need warming up
            else:
                if self._is_unresponsive(interactions):
                    return EngagementState.UNRESPONSIVE
                else:
                    return EngagementState.NURTURING
            
        except Exception as e:
            self.logger.error(f"Error determining engagement state: {e}")
            return EngagementState.INITIAL_OUTREACH
    
    def _has_recent_positive_interaction(self, interactions: List[Dict[str, Any]]) -> bool:
        """Check if lead has recent positive interactions"""
        if not interactions:
            return False
        
        recent_cutoff = datetime.now() - timedelta(days=7)
        for interaction in interactions:
            try:
                timestamp = pd.to_datetime(interaction['timestamp'])
                if (timestamp > recent_cutoff and 
                    interaction.get('outcome') == 'positive'):
                    return True
            except Exception:
                continue
        
        return False
    
    def _is_actively_engaging(self, interactions: List[Dict[str, Any]]) -> bool:
        """Check if lead is actively engaging"""
        if len(interactions) < 2:
            return False
        
        # Check for engagement in last 30 days
        recent_cutoff = datetime.now() - timedelta(days=30)
        recent_interactions = []
        
        for interaction in interactions:
            try:
                timestamp = pd.to_datetime(interaction['timestamp'])
                if timestamp > recent_cutoff:
                    recent_interactions.append(interaction)
            except Exception:
                continue
        
        # Consider actively engaging if multiple recent interactions
        return len(recent_interactions) >= 2
    
    def _is_unresponsive(self, interactions: List[Dict[str, Any]]) -> bool:
        """Check if lead is unresponsive"""
        if len(interactions) < 3:
            return False
        
        # Check for lack of positive responses
        positive_interactions = sum(1 for i in interactions if i.get('outcome') == 'positive')
        return positive_interactions == 0 and len(interactions) >= self.max_outreach_attempts
    
    async def _create_engagement_strategy(
        self,
        lead_context: Dict[str, Any],
        memory_context: Dict[str, Any],
        engagement_state: EngagementState,
        agent_context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Create rule-based engagement strategy"""
        
        lead_info = lead_context['lead_info']
        interactions = lead_context.get('interactions', [])
        
        strategy = {
            'engagement_state': engagement_state.value,
            'lead_profile': self._create_lead_profile_summary(lead_info),
            'messaging_approach': self._determine_messaging_approach(lead_info, interactions, engagement_state),
            'channel_sequence': self._plan_channel_sequence(lead_info, interactions, engagement_state),
            'content_strategy': self._plan_content_strategy(lead_info, engagement_state, agent_context),
            'timing_optimization': self._optimize_timing(lead_info, interactions),
            'personalization_elements': self._identify_personalization_elements(lead_info, memory_context),
            'success_metrics': self._define_success_metrics(engagement_state),
            'fallback_plan': self._create_fallback_plan(engagement_state)
        }
        
        return strategy
    
    def _create_lead_profile_summary(self, lead_info: Dict[str, Any]) -> Dict[str, Any]:
        """Create concise lead profile for personalization"""
        return {
            'company_size': lead_info.get('company_size'),
            'industry': lead_info.get('industry'),
            'persona': lead_info.get('persona'),
            'region': lead_info.get('region'),
            'preferred_channel': lead_info.get('preferred_channel'),
            'gdpr_consent': lead_info.get('gdpr_consent', False)
        }
    
    def _determine_messaging_approach(
        self, 
        lead_info: Dict[str, Any], 
        interactions: List[Dict[str, Any]], 
        state: EngagementState
    ) -> Dict[str, Any]:
        """Determine messaging approach based on lead profile and state"""
        
        persona = lead_info.get('persona', '')
        industry = lead_info.get('industry', '')
        
        # Persona-based messaging
        if persona in ['Founder', 'CMO']:
            tone = 'strategic'
            focus = 'business_outcomes'
            decision_level = 'executive'
        elif persona in ['Marketing Manager', 'Sales Lead']:
            tone = 'tactical'
            focus = 'operational_benefits'
            decision_level = 'manager'
        else:
            tone = 'informative'
            focus = 'feature_benefits'
            decision_level = 'user'
        
        # State-based adjustments
        if state == EngagementState.INITIAL_OUTREACH:
            approach = 'introduction'
            urgency = 'low'
        elif state == EngagementState.NURTURING:
            approach = 'educational'
            urgency = 'medium'
        elif state == EngagementState.QUALIFIED:
            approach = 'solution_focused'
            urgency = 'high'
        else:
            approach = 'relationship_building'
            urgency = 'low'
        
        return {
            'tone': tone,
            'focus': focus,
            'decision_level': decision_level,
            'approach': approach,
            'urgency': urgency,
            'key_messages': self._generate_key_messages(persona, industry, state),
            'value_propositions': self._generate_value_propositions(persona, industry)
        }
    
    def _generate_key_messages(
        self, 
        persona: str, 
        industry: str, 
        state: EngagementState
    ) -> List[str]:
        """Generate key messages based on persona and industry"""
        
        messages = []
        
        # Persona-specific messages
        if persona in ['Founder', 'CMO']:
            messages.extend([
                "Drive strategic growth and competitive advantage",
                "Achieve measurable ROI and business impact",
                "Scale operations efficiently"
            ])
        elif persona in ['Marketing Manager', 'Sales Lead']:
            messages.extend([
                "Improve campaign performance and lead quality",
                "Streamline processes and save time",
                "Demonstrate clear attribution and ROI"
            ])
        else:
            messages.extend([
                "Simplify daily workflows",
                "Access powerful features and insights",
                "Get expert support and training"
            ])
        
        # Industry-specific messages
        if industry == 'SaaS':
            messages.append("Accelerate customer acquisition and retention")
        elif industry == 'HealthTech':
            messages.append("Improve patient outcomes while reducing costs")
        elif industry == 'Manufacturing':
            messages.append("Optimize supply chain and operational efficiency")
        
        # State-specific messages
        if state == EngagementState.QUALIFIED:
            messages.append("Ready to discuss your specific requirements")
        
        return messages[:3]  # Limit to top 3 messages
    
    def _generate_value_propositions(self, persona: str, industry: str) -> List[str]:
        """Generate value propositions based on profile"""
        
        props = []
        
        # Base value propositions
        base_props = [
            "Proven solution with 95% customer satisfaction",
            "Implementation in under 30 days",
            "24/7 expert support included",
            "No long-term contracts required"
        ]
        
        # Industry-specific props
        industry_props = {
            'SaaS': ["Built for SaaS companies by SaaS experts", "Integrate with your existing tech stack"],
            'HealthTech': ["HIPAA compliant and secure", "Designed for healthcare workflows"],
            'Manufacturing': ["Scales with your production needs", "Real-time visibility across operations"]
        }
        
        # Combine and prioritize
        props.extend(base_props[:2])
        props.extend(industry_props.get(industry, [])[:2])
        
        return props
    
    def _plan_channel_sequence(
        self, 
        lead_info: Dict[str, Any], 
        interactions: List[Dict[str, Any]], 
        state: EngagementState
    ) -> List[Dict[str, Any]]:
        """Plan optimal sequence of communication channels"""
        
        preferred_channel = lead_info.get('preferred_channel', 'Email')
        gdpr_consent = lead_info.get('gdpr_consent', False)
        
        # Get channel effectiveness data
        channel_scores = self.channel_preferences
        
        sequence = []
        
        # Start with preferred channel if consent given
        if gdpr_consent:
            sequence.append({
                'channel': preferred_channel,
                'timing_hours': 2,  # 2 hours from now
                'content_type': self._get_content_type_for_channel(preferred_channel, state),
                'priority': 'primary'
            })
        
        # Add secondary channels based on effectiveness and state
        if state in [EngagementState.INITIAL_OUTREACH, EngagementState.QUALIFIED]:
            # Multi-channel approach for high-priority leads
            secondary_channels = self._select_secondary_channels(preferred_channel, channel_scores)
            
            for i, channel in enumerate(secondary_channels[:2]):  # Max 2 additional channels
                sequence.append({
                    'channel': channel,
                    'timing_hours': 24 + (i * 24),  # Space out over days
                    'content_type': self._get_content_type_for_channel(channel, state),
                    'priority': 'secondary'
                })
        
        elif state == EngagementState.NURTURING:
            # Long-term nurturing sequence
            sequence.extend([
                {
                    'channel': 'Email',
                    'timing_hours': 24 * 7,  # Weekly
                    'content_type': 'educational_content',
                    'priority': 'nurturing'
                },
                {
                    'channel': preferred_channel,
                    'timing_hours': 24 * 14,  # Bi-weekly check-in
                    'content_type': 'relationship_building',
                    'priority': 'nurturing'
                }
            ])
        
        return sequence
    
    def _get_content_type_for_channel(self, channel: str, state: EngagementState) -> str:
        """Get appropriate content type for channel and state"""
        
        content_matrix = {
            'Email': {
                EngagementState.INITIAL_OUTREACH: 'introduction_email',
                EngagementState.NURTURING: 'educational_content',
                EngagementState.QUALIFIED: 'demo_invitation',
                EngagementState.FOLLOW_UP: 'follow_up_email'
            },
            'Call': {
                EngagementState.INITIAL_OUTREACH: 'discovery_call',
                EngagementState.QUALIFIED: 'consultation_call',
                EngagementState.FOLLOW_UP: 'check_in_call'
            },
            'SMS': {
                EngagementState.INITIAL_OUTREACH: 'brief_introduction',
                EngagementState.FOLLOW_UP: 'quick_check_in'
            },
            'Social': {
                EngagementState.INITIAL_OUTREACH: 'social_introduction',
                EngagementState.NURTURING: 'content_sharing'
            }
        }
        
        return content_matrix.get(channel, {}).get(state, 'generic_outreach')
    
    def _select_secondary_channels(self, primary_channel: str, channel_scores: Dict[str, Any]) -> List[str]:
        """Select best secondary channels based on effectiveness"""
        
        # Exclude primary channel
        available_channels = [ch for ch in channel_scores.keys() if ch != primary_channel]
        
        # Sort by effectiveness (positive rate)
        available_channels.sort(
            key=lambda ch: channel_scores[ch].get('positive_rate', 0), 
            reverse=True
        )
        
        return available_channels[:3]  # Top 3 secondary channels
    
    def _plan_content_strategy(
        self, 
        lead_info: Dict[str, Any], 
        state: EngagementState,
        agent_context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Plan content strategy based on lead profile and state"""
        
        industry = lead_info.get('industry')
        persona = lead_info.get('persona')
        company_size = lead_info.get('company_size')
        
        # Get relevant A/B variants
        campaign_id = lead_info.get('campaign_id')
        variants = self.ab_variants.get(campaign_id, {})
        
        strategy = {
            'content_themes': self._get_content_themes(industry, persona, state),
            'personalization_tokens': self._get_personalization_tokens(lead_info, agent_context),
            'ab_test_variants': variants,
            'content_calendar': self._create_content_calendar(state),
            'success_stories': self._select_relevant_success_stories(industry, company_size),
            'educational_resources': self._select_educational_resources(persona, industry)
        }
        
        return strategy
    
    def _get_content_themes(self, industry: str, persona: str, state: EngagementState) -> List[str]:
        """Get relevant content themes"""
        
        themes = []
        
        # Industry themes
        industry_themes = {
            'SaaS': ['customer_acquisition', 'churn_reduction', 'product_analytics'],
            'HealthTech': ['patient_outcomes', 'compliance', 'cost_reduction'],
            'Manufacturing': ['operational_efficiency', 'supply_chain', 'quality_control'],
            'Retail': ['customer_experience', 'inventory_management', 'omnichannel'],
            'Media': ['audience_engagement', 'content_distribution', 'monetization']
        }
        
        themes.extend(industry_themes.get(industry, ['general_business_value']))
        
        # Persona themes
        if persona in ['Founder', 'CMO']:
            themes.extend(['strategic_growth', 'competitive_advantage', 'roi_optimization'])
        elif persona in ['Marketing Manager', 'Sales Lead']:
            themes.extend(['campaign_optimization', 'lead_generation', 'attribution'])
        
        # State-specific themes
        if state == EngagementState.QUALIFIED:
            themes.extend(['implementation', 'custom_solutions', 'success_metrics'])
        
        return list(set(themes))[:5]  # Remove duplicates, limit to 5
    
    def _get_personalization_tokens(self, lead_info: Dict[str, Any], agent_context: Dict[str, Any]) -> Dict[str, str]:
        """Generate personalization tokens for content"""
        
        return {
            'company_size': lead_info.get('company_size', 'your organization'),
            'industry': lead_info.get('industry', 'your industry'),
            'persona': lead_info.get('persona', 'professional'),
            'region': lead_info.get('region', 'your region'),
            'lead_score': str(agent_context.get('lead_score', 'qualified')),
            'primary_pain_point': self._infer_primary_pain_point(lead_info),
            'business_priority': self._infer_business_priority(lead_info)
        }
    
    def _infer_primary_pain_point(self, lead_info: Dict[str, Any]) -> str:
        """Infer primary pain point from lead profile"""
        
        industry = lead_info.get('industry', '')
        persona = lead_info.get('persona', '')
        company_size = lead_info.get('company_size', '')
        
        # Industry-based pain points
        industry_pain_points = {
            'SaaS': 'customer acquisition cost',
            'HealthTech': 'operational efficiency',
            'Manufacturing': 'supply chain visibility',
            'Retail': 'customer experience',
            'Media': 'audience engagement'
        }
        
        # Size-based adjustments
        if company_size in ['1-10', '11-50']:
            return 'resource constraints'
        elif company_size in ['5000+']:
            return 'scale and complexity'
        
        return industry_pain_points.get(industry, 'operational efficiency')
    
    def _infer_business_priority(self, lead_info: Dict[str, Any]) -> str:
        """Infer business priority from lead profile"""
        
        persona = lead_info.get('persona', '')
        
        persona_priorities = {
            'Founder': 'growth and profitability',
            'CMO': 'marketing effectiveness',
            'Marketing Manager': 'campaign performance',
            'Sales Lead': 'lead conversion',
            'Procurement': 'cost optimization',
            'Engineer': 'technical excellence'
        }
        
        return persona_priorities.get(persona, 'business efficiency')
    
    def _create_content_calendar(self, state: EngagementState) -> List[Dict[str, Any]]:
        """Create content calendar based on engagement state"""
        
        calendar = []
        
        if state == EngagementState.INITIAL_OUTREACH:
            calendar = [
                {'day': 0, 'content_type': 'introduction', 'channel': 'primary'},
                {'day': 3, 'content_type': 'value_proposition', 'channel': 'email'},
                {'day': 7, 'content_type': 'social_proof', 'channel': 'primary'}
            ]
        
        elif state == EngagementState.NURTURING:
            calendar = [
                {'day': 0, 'content_type': 'educational', 'channel': 'email'},
                {'day': 7, 'content_type': 'case_study', 'channel': 'email'},
                {'day': 14, 'content_type': 'webinar_invite', 'channel': 'primary'},
                {'day': 21, 'content_type': 'industry_insights', 'channel': 'email'},
                {'day': 28, 'content_type': 'check_in', 'channel': 'primary'}
            ]
        
        elif state == EngagementState.QUALIFIED:
            calendar = [
                {'day': 0, 'content_type': 'demo_invitation', 'channel': 'primary'},
                {'day': 2, 'content_type': 'custom_proposal', 'channel': 'email'},
                {'day': 5, 'content_type': 'follow_up_call', 'channel': 'call'}
            ]
        
        return calendar
    
    def _select_relevant_success_stories(self, industry: str, company_size: str) -> List[Dict[str, Any]]:
        """Select relevant success stories and case studies"""
        
        # This would typically pull from a content database
        # For now, returning structured examples
        
        stories = [
            {
                'title': f'How {industry} Company Increased Efficiency by 40%',
                'company_size': company_size,
                'industry': industry,
                'key_metrics': ['40% efficiency gain', '25% cost reduction', '60% faster implementation'],
                'relevance_score': 0.9
            }
        ]
        
        return stories
    
    def _select_educational_resources(self, persona: str, industry: str) -> List[Dict[str, Any]]:
        """Select relevant educational resources"""
        
        resources = []
        
        # Persona-specific resources
        if persona in ['Founder', 'CMO']:
            resources.extend([
                {'type': 'whitepaper', 'title': f'Strategic Guide to {industry} Growth', 'persona_fit': 'high'},
                {'type': 'webinar', 'title': 'Leadership Insights for Modern Business', 'persona_fit': 'high'}
            ])
        elif persona in ['Marketing Manager', 'Sales Lead']:
            resources.extend([
                {'type': 'guide', 'title': f'{industry} Marketing Best Practices', 'persona_fit': 'high'},
                {'type': 'template', 'title': 'Campaign Optimization Toolkit', 'persona_fit': 'high'}
            ])
        
        # Industry-specific resources
        industry_resources = {
            'SaaS': [{'type': 'calculator', 'title': 'SaaS Metrics Calculator', 'industry_fit': 'high'}],
            'HealthTech': [{'type': 'compliance_guide', 'title': 'Healthcare Compliance Handbook', 'industry_fit': 'high'}]
        }
        
        resources.extend(industry_resources.get(industry, []))
        
        return resources
    
    def _optimize_timing(self, lead_info: Dict[str, Any], interactions: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Optimize timing based on historical patterns and preferences"""
        
        region = lead_info.get('region', 'US')
        
        # Default business hours by region
        region_hours = {
            'US': {'start': 9, 'end': 17, 'timezone': 'EST'},
            'EU': {'start': 8, 'end': 16, 'timezone': 'CET'},
            'APAC': {'start': 9, 'end': 18, 'timezone': 'JST'},
            'LATAM': {'start': 10, 'end': 18, 'timezone': 'BRT'},
            'MEA': {'start': 8, 'end': 16, 'timezone': 'GST'},
            'India': {'start': 9, 'end': 17, 'timezone': 'IST'}
        }
        
        # Analyze historical interaction patterns
        best_hours = self.engagement_patterns.get('best_hours', [10, 14, 16])
        best_days = self.engagement_patterns.get('best_days', [1, 2, 3])  # Tue, Wed, Thu
        
        # Personalize based on lead's interaction history
        if interactions:
            lead_interaction_hours = []
            for interaction in interactions:
                try:
                    timestamp = pd.to_datetime(interaction['timestamp'])
                    if interaction.get('outcome') == 'positive':
                        lead_interaction_hours.append(timestamp.hour)
                except Exception:
                    continue
            
            if lead_interaction_hours:
                # Use lead's preferred hours if available
                from collections import Counter
                preferred_hours = [h for h, count in Counter(lead_interaction_hours).most_common(3)]
                best_hours = preferred_hours[:3] + best_hours[:2]  # Combine personal and global
        
        return {
            'business_hours': region_hours.get(region, region_hours['US']),
            'optimal_hours': best_hours[:3],
            'optimal_days': best_days,
            'avoid_hours': [0, 1, 2, 3, 4, 5, 22, 23],  # Late night/early morning
            'timezone_consideration': True,
            'frequency_cap': self._calculate_frequency_cap(interactions)
        }
    
    def _calculate_frequency_cap(self, interactions: List[Dict[str, Any]]) -> Dict[str, int]:
        """Calculate appropriate communication frequency"""
        
        # Base frequency caps
        frequency_cap = {
            'daily_max': 1,
            'weekly_max': 3,
            'monthly_max': 8
        }
        
        # Adjust based on engagement level
        if interactions:
            engagement_score = self._calculate_engagement_score(interactions)
            
            if engagement_score > 0.7:  # High engagement
                frequency_cap['daily_max'] = 2
                frequency_cap['weekly_max'] = 5
            elif engagement_score < 0.3:  # Low engagement
                frequency_cap['daily_max'] = 1
                frequency_cap['weekly_max'] = 2
                frequency_cap['monthly_max'] = 4
        
        return frequency_cap
    
    def _calculate_engagement_score(self, interactions: List[Dict[str, Any]]) -> float:
        """Calculate overall engagement score"""
        if not interactions:
            return 0.0
        
        positive_count = sum(1 for i in interactions if i.get('outcome') == 'positive')
        total_count = len(interactions)
        
        return positive_count / total_count
    
    def _identify_personalization_elements(
        self, 
        lead_info: Dict[str, Any], 
        memory_context: Dict[str, Any]
    ) -> Dict[str, List[str]]:
        """Identify elements for personalization"""
        
        elements = {
            'industry_specific': [],
            'role_specific': [],
            'company_size_specific': [],
            'behavioral': [],
            'geographic': []
        }
        
        # Industry-specific elements
        industry = lead_info.get('industry', '')
        if industry:
            elements['industry_specific'] = [
                f'{industry} industry expertise',
                f'{industry}-specific use cases',
                f'{industry} compliance considerations'
            ]
        
        # Role-specific elements
        persona = lead_info.get('persona', '')
        if persona:
            elements['role_specific'] = [
                f'{persona} pain points',
                f'{persona} success metrics',
                f'{persona} decision criteria'
            ]
        
        # Company size specific
        company_size = lead_info.get('company_size', '')
        if company_size:
            if company_size in ['1-10', '11-50']:
                elements['company_size_specific'] = [
                    'Small business focus',
                    'Cost-effective solutions',
                    'Quick implementation'
                ]
            elif company_size in ['5000+']:
                elements['company_size_specific'] = [
                    'Enterprise scalability',
                    'Advanced integrations',
                    'Dedicated support'
                ]
        
        # Behavioral elements from memory
        long_term_profile = memory_context.get('long_term_profile', {})
        if long_term_profile:
            preferences = long_term_profile.get('preferences', {})
            if preferences:
                elements['behavioral'] = [
                    f"Prefers {preferences.get('preferred_channel', 'email')} communication",
                    f"Best contact time: {preferences.get('contact_time', 'business hours')}"
                ]
        
        # Geographic elements
        region = lead_info.get('region', '')
        if region:
            elements['geographic'] = [
                f'{region} market expertise',
                f'Local {region} support team',
                f'{region} compliance knowledge'
            ]
        
        return elements
    
    def _define_success_metrics(self, state: EngagementState) -> Dict[str, Any]:
        """Define success metrics for the engagement"""
        
        base_metrics = {
            'response_rate': {'target': 0.15, 'measurement': 'responses / outreach'},
            'positive_response_rate': {'target': 0.10, 'measurement': 'positive responses / outreach'},
            'engagement_score': {'target': 0.20, 'measurement': 'weighted interaction score'}
        }
        
        state_specific = {
            EngagementState.INITIAL_OUTREACH: {
                'reply_within_48h': {'target': 0.12, 'measurement': 'replies within 48h / outreach'}
            },
            EngagementState.NURTURING: {
                'content_engagement': {'target': 0.08, 'measurement': 'content clicks / sends'},
                'progression_rate': {'target': 0.05, 'measurement': 'leads progressing to qualified / total'}
            },
            EngagementState.QUALIFIED: {
                'meeting_booking_rate': {'target': 0.30, 'measurement': 'meetings booked / qualified outreach'},
                'demo_completion_rate': {'target': 0.70, 'measurement': 'demos completed / demos scheduled'}
            }
        }
        
        metrics = {**base_metrics}
        metrics.update(state_specific.get(state, {}))
        
        return metrics
    
    def _create_fallback_plan(self, state: EngagementState) -> Dict[str, Any]:
        """Create fallback plan for non-responsive leads"""
        
        fallback_plans = {
            EngagementState.INITIAL_OUTREACH: {
                'trigger': 'no_response_72h',
                'actions': [
                    'Switch to secondary channel',
                    'Adjust messaging tone',
                    'Try different time/day'
                ],
                'escalation': 'after_5_attempts'
            },
            EngagementState.NURTURING: {
                'trigger': 'no_engagement_2_weeks',
                'actions': [
                    'Reduce frequency',
                    'Change content type',
                    'Try re-engagement campaign'
                ],
                'escalation': 'after_8_weeks'
            },
            EngagementState.QUALIFIED: {
                'trigger': 'no_response_24h',
                'actions': [
                    'Direct phone call',
                    'Executive outreach',
                    'Alternative meeting times'
                ],
                'escalation': 'after_1_week'
            }
        }
        
        return fallback_plans.get(state, {
            'trigger': 'no_response_1_week',
            'actions': ['Review and adjust strategy'],
            'escalation': 'manual_review'
        })
    
    def _get_campaign_context(self, lead_context: Dict[str, Any]) -> Dict[str, Any]:
        """Get campaign context for AI analysis"""
        
        lead_info = lead_context['lead_info']
        campaign_id = lead_info.get('campaign_id')
        
        if campaign_id:
            try:
                return self.data_loader.get_campaign_context(campaign_id)
            except Exception as e:
                self.logger.error(f"Error getting campaign context: {e}")
        
        return {}
    
    async def _combine_strategies(
        self, 
        rule_strategy: Dict[str, Any], 
        ai_strategy: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Combine rule-based and AI-generated strategies"""
        
        # If AI strategy failed, use rule-based
        if 'error' in ai_strategy:
            self.logger.warning(f"AI strategy failed: {ai_strategy['error']}")
            return rule_strategy
        
        # Merge strategies intelligently
        combined = rule_strategy.copy()
        
        # Use AI messaging if available and high quality
        if 'messaging_approach' in ai_strategy:
            ai_messaging = ai_strategy['messaging_approach']
            if len(ai_messaging.get('key_messages', [])) > 0:
                # Combine key messages
                rule_messages = combined['messaging_approach'].get('key_messages', [])
                ai_messages = ai_messaging.get('key_messages', [])
                
                combined['messaging_approach']['key_messages'] = list(set(rule_messages + ai_messages))[:5]
                
                # Use AI tone if appropriate
                if ai_messaging.get('tone'):
                    combined['messaging_approach']['ai_recommended_tone'] = ai_messaging['tone']
        
        # Enhance personalization with AI insights
        if 'personalization_elements' in ai_strategy:
            ai_personalization = ai_strategy['personalization_elements']
            rule_personalization = combined.get('personalization_elements', {})
            
            # Merge personalization elements
            for category, elements in ai_personalization.items():
                if category in rule_personalization:
                    rule_personalization[category].extend(elements)
                    rule_personalization[category] = list(set(rule_personalization[category]))  # Remove duplicates
                else:
                    rule_personalization[category] = elements
        
        # Add AI insights as additional context
        combined['ai_insights'] = {
            'generated_at': datetime.now(),
            'messaging_recommendations': ai_strategy.get('messaging_approach', {}),
            'channel_recommendations': ai_strategy.get('channel_sequence', []),
            'ab_test_suggestions': ai_strategy.get('ab_test_suggestions', [])
        }
        
        return combined
    
    async def _execute_engagement_actions(
        self, 
        lead_id: str, 
        strategy: Dict[str, Any], 
        state: EngagementState
    ) -> Dict[str, Any]:
        """Execute immediate engagement actions based on strategy"""
        
        try:
            executed_actions = []
            
            # Get first channel in sequence
            channel_sequence = strategy.get('channel_sequence', [])
            if not channel_sequence:
                return {'success': False, 'reason': 'No channel sequence defined'}
            
            immediate_channel = channel_sequence[0]
            
            # Simulate action execution (in real implementation, this would trigger actual communications)
            action = {
                'action_type': 'outreach',
                'channel': immediate_channel['channel'],
                'content_type': immediate_channel['content_type'],
                'scheduled_for': datetime.now() + timedelta(hours=immediate_channel['timing_hours']),
                'personalization_applied': True,
                'ab_variant_used': self._select_ab_variant(lead_id, strategy),
                'success': True
            }
            
            executed_actions.append(action)
            
            # Record action for tracking
            await self._record_engagement_action(lead_id, action, strategy)
            
            self.logger.info(f"Scheduled {action['channel']} outreach for lead {lead_id}")
            
            return {
                'success': True,
                'executed_actions': executed_actions,
                'next_action_scheduled': action['scheduled_for'],
                'strategy_state': state.value
            }
            
        except Exception as e:
            self.logger.error(f"Error executing engagement actions: {e}")
            return {
                'success': False,
                'error': str(e),
                'executed_actions': []
            }
    
    def _select_ab_variant(self, lead_id: str, strategy: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Select appropriate A/B variant for the lead"""
        
        try:
            # Get available variants from strategy
            ab_variants = strategy.get('content_strategy', {}).get('ab_test_variants', {})
            
            if not ab_variants:
                return None
            
            # Simple selection based on lead_id hash (ensures consistency)
            lead_hash = hash(lead_id) % 100
            
            # Select channel variants
            for channel, variants in ab_variants.items():
                if variants:
                    variant_index = lead_hash % len(variants)
                    selected_variant = variants[variant_index]
                    
                    return {
                        'channel': channel,
                        'variant': selected_variant,
                        'selection_method': 'hash_based'
                    }
            
            return None
            
        except Exception as e:
            self.logger.error(f"Error selecting A/B variant: {e}")
            return None
    
    async def _record_engagement_action(
        self, 
        lead_id: str, 
        action: Dict[str, Any], 
        strategy: Dict[str, Any]
    ):
        """Record engagement action in memory for tracking"""
        
        try:
            action_record = {
                'lead_id': lead_id,
                'action_type': action['action_type'],
                'channel': action['channel'],
                'content_type': action['content_type'],
                'scheduled_for': action['scheduled_for'],
                'agent_id': self.agent_id,
                'strategy_summary': {
                    'engagement_state': strategy.get('engagement_state'),
                    'messaging_tone': strategy.get('messaging_approach', {}).get('tone'),
                    'personalization_level': len(strategy.get('personalization_elements', {}))
                },
                'created_at': datetime.now()
            }
            
            # Store in short-term memory
            memory_key = f"engagement_action_{lead_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            self.memory_system.short_term.store(memory_key, action_record)
            
        except Exception as e:
            self.logger.error(f"Error recording engagement action: {e}")
    
    async def _update_engagement_memory(
        self, 
        lead_id: str, 
        strategy: Dict[str, Any], 
        state: EngagementState
    ):
        """Update long-term memory with engagement strategy"""
        
        try:
            # Get existing profile
            profile = self.memory_system.long_term.get_lead_profile(lead_id)
            
            # Update with engagement information
            profile.update({
                'last_engagement_strategy': {
                    'state': state.value,
                    'messaging_approach': strategy.get('messaging_approach', {}),
                    'preferred_channels': [ch['channel'] for ch in strategy.get('channel_sequence', [])],
                    'personalization_elements': strategy.get('personalization_elements', {}),
                    'created_at': datetime.now()
                },
                'engagement_history': profile.get('engagement_history', []) + [{
                    'timestamp': datetime.now(),
                    'state': state.value,
                    'channels_used': [ch['channel'] for ch in strategy.get('channel_sequence', [])],
                    'agent_id': self.agent_id
                }]
            })
            
            # Keep only last 20 engagement records
            if len(profile['engagement_history']) > 20:
                profile['engagement_history'] = profile['engagement_history'][-20:]
            
            # Store updated profile
            self.memory_system.long_term.store(lead_id, profile)
            
        except Exception as e:
            self.logger.error(f"Error updating engagement memory: {e}")
    
    async def _record_engagement_pattern(
        self, 
        lead_id: str, 
        strategy: Dict[str, Any], 
        state: EngagementState
    ):
        """Record successful engagement patterns in episodic memory"""
        
        try:
            # Get lead context for pattern analysis
            lead_context = self.data_loader.get_lead_context(lead_id)
            lead_info = lead_context.get('lead_info', {})
            
            scenario = f"engagement_{lead_info.get('industry', 'general')}_{state.value}"
            
            action_sequence = [
                {
                    'action': 'strategy_creation',
                    'messaging_tone': strategy.get('messaging_approach', {}).get('tone'),
                    'channels_selected': len(strategy.get('channel_sequence', [])),
                    'personalization_applied': bool(strategy.get('personalization_elements'))
                },
                {
                    'action': 'content_planning',
                    'content_themes': len(strategy.get('content_strategy', {}).get('content_themes', [])),
                    'ab_variants_available': bool(strategy.get('content_strategy', {}).get('ab_test_variants'))
                },
                {
                    'action': 'timing_optimization',
                    'optimal_hours_used': len(strategy.get('timing_optimization', {}).get('optimal_hours', [])),
                    'frequency_capped': bool(strategy.get('timing_optimization', {}).get('frequency_cap'))
                }
            ]
            
            # Score based on strategy comprehensiveness and expected effectiveness
            outcome_score = self._calculate_strategy_quality_score(strategy)
            
            episode_id = f"engagement_{lead_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            episode = {
                'episode_id': episode_id,
                'scenario': scenario,
                'action_sequence': action_sequence,
                'outcome_score': outcome_score,
                'notes': f"Engagement strategy for {lead_info.get('industry')} {lead_info.get('persona')} in {state.value} state"
            }
            
            self.memory_system.episodic.store(episode_id, episode)
            
            self.logger.info(f"Recorded engagement pattern for {lead_id} with score {outcome_score}")
            
        except Exception as e:
            self.logger.error(f"Error recording engagement pattern: {e}")
    
    def _calculate_strategy_quality_score(self, strategy: Dict[str, Any]) -> float:
        """Calculate quality score for engagement strategy"""
        
        score = 0.0
        max_score = 1.0
        
        # Messaging approach quality (0.3 max)
        messaging = strategy.get('messaging_approach', {})
        if messaging.get('key_messages'):
            score += 0.1
        if messaging.get('value_propositions'):
            score += 0.1
        if messaging.get('tone') and messaging.get('focus'):
            score += 0.1
        
        # Channel strategy quality (0.2 max)
        channels = strategy.get('channel_sequence', [])
        if len(channels) >= 1:
            score += 0.1
        if len(channels) >= 2:
            score += 0.1
        
        # Personalization quality (0.2 max)
        personalization = strategy.get('personalization_elements', {})
        if sum(len(elements) for elements in personalization.values()) >= 3:
            score += 0.1
        if len(personalization.keys()) >= 3:
            score += 0.1
        
        # Content strategy quality (0.15 max)
        content = strategy.get('content_strategy', {})
        if content.get('content_themes'):
            score += 0.075
        if content.get('educational_resources'):
            score += 0.075
        
        # Timing optimization quality (0.15 max)
        timing = strategy.get('timing_optimization', {})
        if timing.get('optimal_hours'):
            score += 0.075
        if timing.get('frequency_cap'):
            score += 0.075
        
        return min(max_score, score)
    
    async def handle_escalation(self, escalation_context: Dict[str, Any]) -> Dict[str, Any]:
        """Handle escalated engagement scenarios"""
        
        try:
            self.logger.info("Handling escalated engagement scenario")
            
            lead_id = escalation_context.get('lead_id')
            escalation_reason = escalation_context.get('escalation_reason', 'Unknown')
            
            # Prepare escalation response based on reason
            if 'unresponsive' in escalation_reason.lower():
                response = await self._handle_unresponsive_escalation(lead_id, escalation_context)
            elif 'complaint' in escalation_reason.lower():
                response = await self._handle_complaint_escalation(lead_id, escalation_context)
            elif 'high_value' in escalation_reason.lower():
                response = await self._handle_high_value_escalation(lead_id, escalation_context)
            else:
                response = await self._handle_general_escalation(lead_id, escalation_context)
            
            return {
                'status': 'escalated',
                'escalation_type': escalation_reason,
                'response_strategy': response,
                'handled_by': self.agent_id,
                'escalated_at': datetime.now()
            }
            
        except Exception as e:
            self.logger.error(f"Error handling escalation: {e}")
            return {'error': str(e), 'status': 'escalation_failed'}
    
    async def _handle_unresponsive_escalation(self, lead_id: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Handle unresponsive lead escalation"""
        
        return {
            'strategy': 'pause_and_reactivation',
            'immediate_actions': [
                'Pause all automated outreach for 30 days',
                'Add to re-engagement campaign',
                'Flag for manual review'
            ],
            'long_term_plan': 'Quarterly re-engagement attempt with fresh messaging',
            'success_metrics': ['Response rate > 5% on re-engagement']
        }
    
    async def _handle_complaint_escalation(self, lead_id: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Handle complaint escalation"""
        
        return {
            'strategy': 'immediate_resolution',
            'immediate_actions': [
                'Stop all outreach immediately',
                'Add to do-not-contact list',
                'Escalate to customer service manager'
            ],
            'long_term_plan': 'Remove from all future campaigns',
            'success_metrics': ['Zero additional complaints', 'Issue resolution within 24h']
        }
    
    async def _handle_high_value_escalation(self, lead_id: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Handle high-value lead escalation"""
        
        return {
            'strategy': 'premium_engagement',
            'immediate_actions': [
                'Assign dedicated account manager',
                'Prepare custom proposal',
                'Schedule executive introduction'
            ],
            'long_term_plan': 'White-glove service with personalized touchpoints',
            'success_metrics': ['Meeting scheduled within 48h', 'Proposal delivered within 1 week']
        }
    
    async def _handle_general_escalation(self, lead_id: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Handle general escalation scenarios"""
        
        return {
            'strategy': 'manual_review_and_optimization',
            'immediate_actions': [
                'Pause automated actions',
                'Review engagement history',
                'Consult with marketing manager'
            ],
            'long_term_plan': 'Implement revised strategy based on manual review',
            'success_metrics': ['Strategy optimization within 3 days']
        }
    
    async def optimize_campaign_engagement(self, campaign_id: str) -> Dict[str, Any]:
        """Optimize engagement strategies for an entire campaign"""
        
        try:
            self.logger.info(f"Optimizing engagement for campaign: {campaign_id}")
            
            # Get campaign context and leads
            campaign_context = self.data_loader.get_campaign_context(campaign_id)
            campaign_leads = campaign_context.get('leads', [])
            
            if not campaign_leads:
                return {'error': 'No leads found for campaign', 'campaign_id': campaign_id}
            
            # Analyze performance across all leads
            performance_analysis = await self._analyze_campaign_engagement_performance(campaign_id, campaign_leads)
            
            # Generate optimization recommendations
            optimizations = await self._generate_engagement_optimizations(performance_analysis)
            
            # Apply optimizations
            optimization_results = await self._apply_engagement_optimizations(campaign_id, optimizations)
            
            return {
                'campaign_id': campaign_id,
                'leads_analyzed': len(campaign_leads),
                'performance_analysis': performance_analysis,
                'optimizations_applied': optimization_results,
                'optimized_by': self.agent_id,
                'optimized_at': datetime.now(),
                'success': True
            }
            
        except Exception as e:
            self.logger.error(f"Error optimizing campaign engagement: {e}")
            return {'error': str(e), 'campaign_id': campaign_id, 'success': False}
    
    async def _analyze_campaign_engagement_performance(
        self, 
        campaign_id: str, 
        leads: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Analyze engagement performance across campaign leads"""
        
        try:
            # Get all interactions for campaign leads
            interactions_df = self.data_loader.get_interactions_data()
            campaign_interactions = interactions_df[
                interactions_df['campaign_id'] == campaign_id
            ]
            
            if campaign_interactions.empty:
                return {'error': 'No interactions found for campaign'}
            
            # Calculate key metrics
            analysis = {
                'total_interactions': len(campaign_interactions),
                'unique_leads_engaged': campaign_interactions['lead_id'].nunique(),
                'engagement_rate': campaign_interactions['lead_id'].nunique() / len(leads),
                'channel_performance': {},
                'outcome_distribution': campaign_interactions['outcome'].value_counts().to_dict(),
                'temporal_patterns': {},
                'response_rates': {}
            }
            
            # Channel performance analysis
            for channel in campaign_interactions['channel'].unique():
                channel_data = campaign_interactions[campaign_interactions['channel'] == channel]
                analysis['channel_performance'][channel] = {
                    'total_interactions': len(channel_data),
                    'unique_leads': channel_data['lead_id'].nunique(),
                    'positive_rate': len(channel_data[channel_data['outcome'] == 'positive']) / len(channel_data),
                    'response_rate': len(channel_data[channel_data['outcome'].notna()]) / len(channel_data)
                }
            
            # Temporal patterns
            campaign_interactions['hour'] = pd.to_datetime(campaign_interactions['timestamp']).dt.hour
            campaign_interactions['day_of_week'] = pd.to_datetime(campaign_interactions['timestamp']).dt.day_of_week
            
            analysis['temporal_patterns'] = {
                'best_hours': campaign_interactions.groupby('hour')['outcome'].apply(
                    lambda x: (x == 'positive').mean()
                ).nlargest(3).to_dict(),
                'best_days': campaign_interactions.groupby('day_of_week')['outcome'].apply(
                    lambda x: (x == 'positive').mean()
                ).nlargest(3).to_dict()
            }
            
            return analysis
            
        except Exception as e:
            self.logger.error(f"Error analyzing campaign performance: {e}")
            return {'error': str(e)}
    
    async def _generate_engagement_optimizations(self, analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Generate optimization recommendations based on performance analysis"""
        
        optimizations = {
            'channel_optimizations': [],
            'timing_optimizations': [],
            'content_optimizations': [],
            'frequency_optimizations': []
        }
        
        try:
            # Channel optimizations
            channel_perf = analysis.get('channel_performance', {})
            best_channels = sorted(
                channel_perf.items(), 
                key=lambda x: x[1].get('positive_rate', 0), 
                reverse=True
            )[:3]
            
            for channel, metrics in best_channels:
                if metrics['positive_rate'] > 0.1:  # 10% positive rate threshold
                    optimizations['channel_optimizations'].append({
                        'action': 'increase_allocation',
                        'channel': channel,
                        'reason': f"High positive rate: {metrics['positive_rate']:.2%}",
                        'recommended_increase': '20%'
                    })
            
            # Timing optimizations
            temporal = analysis.get('temporal_patterns', {})
            best_hours = temporal.get('best_hours', {})
            best_days = temporal.get('best_days', {})
            
            if best_hours:
                top_hour = max(best_hours.items(), key=lambda x: x[1])
                optimizations['timing_optimizations'].append({
                    'action': 'optimize_send_times',
                    'recommendation': f"Focus outreach on hour {top_hour[0]} (success rate: {top_hour[1]:.2%})",
                    'impact_estimate': 'Medium'
                })
            
            if best_days:
                top_day = max(best_days.items(), key=lambda x: x[1])
                day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
                optimizations['timing_optimizations'].append({
                    'action': 'optimize_send_days',
                    'recommendation': f"Prioritize {day_names[top_day[0]]} sends (success rate: {top_day[1]:.2%})",
                    'impact_estimate': 'Medium'
                })
            
            # Content optimizations
            outcome_dist = analysis.get('outcome_distribution', {})
            negative_rate = outcome_dist.get('negative', 0) / sum(outcome_dist.values())
            
            if negative_rate > 0.1:  # More than 10% negative responses
                optimizations['content_optimizations'].append({
                    'action': 'revise_messaging',
                    'reason': f"High negative response rate: {negative_rate:.2%}",
                    'recommendation': 'A/B test new messaging approaches',
                    'priority': 'High'
                })
            
            # Frequency optimizations
            engagement_rate = analysis.get('engagement_rate', 0)
            if engagement_rate < 0.2:  # Less than 20% engagement
                optimizations['frequency_optimizations'].append({
                    'action': 'adjust_frequency',
                    'recommendation': 'Reduce outreach frequency to avoid saturation',
                    'suggested_change': 'Decrease by 30%'
                })
            
            return optimizations
            
        except Exception as e:
            self.logger.error(f"Error generating optimizations: {e}")
            return optimizations
    
    async def _apply_engagement_optimizations(
        self, 
        campaign_id: str, 
        optimizations: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Apply engagement optimizations to campaign"""
        
        results = {
            'applied_optimizations': [],
            'failed_optimizations': [],
            'estimated_impact': {}
        }
        
        try:
            # Apply channel optimizations
            for opt in optimizations.get('channel_optimizations', []):
                try:
                    # In a real implementation, this would update campaign settings
                    result = {
                        'optimization_type': 'channel',
                        'action': opt['action'],
                        'channel': opt['channel'],
                        'status': 'applied',
                        'applied_at': datetime.now()
                    }
                    results['applied_optimizations'].append(result)
                except Exception as e:
                    results['failed_optimizations'].append({
                        'optimization': opt,
                        'error': str(e)
                    })
            
            # Apply timing optimizations
            for opt in optimizations.get('timing_optimizations', []):
                try:
                    result = {
                        'optimization_type': 'timing',
                        'action': opt['action'],
                        'recommendation': opt['recommendation'],
                        'status': 'applied',
                        'applied_at': datetime.now()
                    }
                    results['applied_optimizations'].append(result)
                except Exception as e:
                    results['failed_optimizations'].append({
                        'optimization': opt,
                        'error': str(e)
                    })
            
            # Estimate impact
            results['estimated_impact'] = {
                'engagement_rate_improvement': '15-25%',
                'positive_response_improvement': '10-20%',
                'cost_efficiency_improvement': '5-15%'
            }
            
            self.logger.info(f"Applied {len(results['applied_optimizations'])} optimizations to campaign {campaign_id}")
            
            return results
            
        except Exception as e:
            self.logger.error(f"Error applying optimizations: {e}")
            return results
    
    def get_engagement_statistics(self) -> Dict[str, Any]:
        """Get engagement performance statistics"""
        
        try:
            interactions_df = self.data_loader.get_interactions_data()
            
            # Filter for engagement agent interactions (if agent_id column exists)
            if 'agent_id' in interactions_df.columns:
                agent_interactions = interactions_df[
                    interactions_df['agent_id'] == self.agent_id
                ]
            else:
                agent_interactions = interactions_df
            
            stats = {
                'total_interactions': len(agent_interactions),
                'unique_leads_engaged': agent_interactions['lead_id'].nunique(),
                'channel_distribution': agent_interactions['channel'].value_counts().to_dict(),
                'outcome_distribution': agent_interactions['outcome'].value_counts().to_dict(),
                'engagement_rates_by_channel': {},
                'temporal_patterns': {},
                'agent_performance': self.get_performance_metrics()
            }
            
            # Calculate engagement rates by channel
            for channel in agent_interactions['channel'].unique():
                channel_data = agent_interactions[agent_interactions['channel'] == channel]
                positive_rate = len(channel_data[channel_data['outcome'] == 'positive']) / len(channel_data)
                response_rate = len(channel_data[channel_data['outcome'].notna()]) / len(channel_data)
                
                stats['engagement_rates_by_channel'][channel] = {
                    'positive_rate': round(positive_rate, 3),
                    'response_rate': round(response_rate, 3),
                    'total_interactions': len(channel_data)
                }
            
            # Temporal analysis
            if len(agent_interactions) > 0:
                agent_interactions['hour'] = pd.to_datetime(agent_interactions['timestamp']).dt.hour
                agent_interactions['day_of_week'] = pd.to_datetime(agent_interactions['timestamp']).dt.day_of_week
                
                stats['temporal_patterns'] = {
                    'best_hours': agent_interactions.groupby('hour')['outcome'].apply(
                        lambda x: (x == 'positive').mean()
                    ).nlargest(3).to_dict(),
                    'hourly_distribution': agent_interactions['hour'].value_counts().to_dict(),
                    'daily_distribution': agent_interactions['day_of_week'].value_counts().to_dict()
                }
            
            return stats
            
        except Exception as e:
            self.logger.error(f"Error calculating engagement statistics: {e}")
            return {'error': str(e)}