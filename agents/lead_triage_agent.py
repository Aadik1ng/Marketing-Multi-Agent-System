from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import logging

from agents.base_agent import BaseAgent, AgentType, AgentState, MessageType
from utils.data_loader import DataLoader
from utils.gemini_client import GeminiClient
from memory.memory_system import AdaptiveMemorySystem
from config import Config

logger = logging.getLogger(__name__)

class LeadTriageAgent(BaseAgent):
    """
    Lead Triage Agent: Intelligent lead categorization and scoring system
    
    Core Responsibilities:
    - Analyze incoming lead data using multi-dimensional scoring
    - Categorize leads into Campaign Qualified, Cold Lead, or General Inquiry
    - Utilize episodic memory for pattern recognition
    - Maintain lead qualification confidence scores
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
            agent_type=AgentType.LEAD_TRIAGE,
            data_loader=data_loader,
            gemini_client=gemini_client,
            memory_system=memory_system
        )
        
        # Triage-specific configuration
        self.score_threshold_campaign_qualified = Config.LEAD_SCORE_THRESHOLD
        self.confidence_threshold = 0.75
        
        # ML models for lead scoring
        self.scoring_model = None
        self.scaler = StandardScaler()
        
        # Feature importance weights
        self.feature_weights = {
            'demographic_fit': 0.25,
            'engagement_frequency': 0.20,
            'interaction_quality': 0.20,
            'behavioral_patterns': 0.15,
            'firmographic_fit': 0.15,
            'temporal_factors': 0.05
        }
        
        # Initialize and train models
        self._initialize_models()
        
        self.logger.info("Lead Triage Agent initialized successfully")
    
    def _initialize_models(self):
        """Initialize and train ML models for lead scoring"""
        try:
            # Load training data
            leads_df = self.data_loader.get_leads_data()
            interactions_df = self.data_loader.get_interactions_data()
            conversions_df = self.data_loader.get_conversions_data()
            
            # Prepare training features
            features, labels = self._prepare_training_data(leads_df, interactions_df, conversions_df)
            
            if len(features) > 0:
                # Train scoring model
                self.scoring_model = RandomForestClassifier(
                    n_estimators=100,
                    max_depth=10,
                    random_state=42
                )
                
                # Scale features
                features_scaled = self.scaler.fit_transform(features)
                
                # Train model
                self.scoring_model.fit(features_scaled, labels)
                
                self.logger.info("Lead scoring model trained successfully")
            else:
                self.logger.warning("Insufficient training data for lead scoring model")
                
        except Exception as e:
            self.logger.error(f"Error initializing models: {e}")
    
    def _prepare_training_data(
        self, 
        leads_df: pd.DataFrame, 
        interactions_df: pd.DataFrame, 
        conversions_df: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare training data for the lead scoring model"""
        
        features = []
        labels = []
        
        for _, lead in leads_df.iterrows():
            try:
                lead_id = lead['lead_id']
                
                # Extract features
                feature_vector = self._extract_lead_features(lead, interactions_df, conversions_df)
                
                # Determine label (1 for high-quality leads, 0 for low-quality)
                label = self._determine_lead_quality_label(lead, conversions_df)
                
                if feature_vector is not None and label is not None:
                    features.append(feature_vector)
                    labels.append(label)
                    
            except Exception as e:
                self.logger.error(f"Error preparing training data for lead {lead.get('lead_id', 'unknown')}: {e}")
                continue
        
        return np.array(features) if features else np.array([]), np.array(labels) if labels else np.array([])
    
    def _extract_lead_features(
        self, 
        lead: pd.Series, 
        interactions_df: pd.DataFrame, 
        conversions_df: pd.DataFrame
    ) -> Optional[List[float]]:
        """Extract feature vector from lead data"""
        
        try:
            lead_id = lead['lead_id']
            lead_interactions = interactions_df[interactions_df['lead_id'] == lead_id]
            
            features = []
            
            # Demographic features
            features.extend([
                self._encode_company_size(lead['company_size']),
                self._encode_industry(lead['industry']),
                self._encode_persona(lead['persona']),
                self._encode_region(lead['region'])
            ])
            
            # Engagement features
            features.extend([
                len(lead_interactions),  # Total interactions
                len(lead_interactions[lead_interactions['outcome'] == 'positive']),  # Positive outcomes
                self._calculate_engagement_velocity(lead_interactions),
                self._calculate_channel_diversity(lead_interactions)
            ])
            
            # Behavioral features
            features.extend([
                self._calculate_response_rate(lead_interactions),
                self._calculate_session_duration(lead_interactions),
                self._encode_preferred_channel(lead['preferred_channel'])
            ])
            
            # Temporal features
            features.extend([
                self._calculate_recency_score(lead),
                self._calculate_time_to_first_interaction(lead, lead_interactions)
            ])
            
            # Firmographic features
            features.extend([
                1 if lead['gdpr_consent'] else 0,
                lead['lead_score'] / 100.0 if pd.notna(lead['lead_score']) else 0.5
            ])
            
            return features
            
        except Exception as e:
            self.logger.error(f"Error extracting features: {e}")
            return None
    
    def _determine_lead_quality_label(self, lead: pd.Series, conversions_df: pd.DataFrame) -> Optional[int]:
        """Determine if lead is high-quality (1) or low-quality (0)"""
        try:
            lead_id = lead['lead_id']
            
            # Check if lead converted
            has_conversion = lead_id in conversions_df['lead_id'].values
            
            # High-quality indicators
            high_quality_indicators = [
                has_conversion,
                lead['lead_status'] == 'Qualified',
                lead['triage_category'] == 'Campaign Qualified',
                lead['lead_score'] >= self.score_threshold_campaign_qualified
            ]
            
            # Return 1 if at least 2 indicators are true
            return 1 if sum(high_quality_indicators) >= 2 else 0
            
        except Exception as e:
            self.logger.error(f"Error determining lead quality label: {e}")
            return None
    
    def _encode_company_size(self, company_size: str) -> float:
        """Encode company size as numeric feature"""
        size_mapping = {
            '1-10': 0.1,
            '11-50': 0.3,
            '51-200': 0.5,
            '201-1000': 0.7,
            '1001-5000': 0.9,
            '5000+': 1.0
        }
        return size_mapping.get(company_size, 0.5)
    
    def _encode_industry(self, industry: str) -> float:
        """Encode industry as numeric feature based on conversion rates"""
        # This could be learned from historical data
        industry_scores = {
            'SaaS': 0.9,
            'HealthTech': 0.8,
            'Manufacturing': 0.7,
            'Retail': 0.6,
            'Media': 0.5
        }
        return industry_scores.get(industry, 0.5)
    
    def _encode_persona(self, persona: str) -> float:
        """Encode persona as numeric feature"""
        persona_scores = {
            'Founder': 0.9,
            'CMO': 0.85,
            'Marketing Manager': 0.7,
            'Sales Lead': 0.6,
            'Procurement': 0.5,
            'Engineer': 0.4
        }
        return persona_scores.get(persona, 0.5)
    
    def _encode_region(self, region: str) -> float:
        """Encode region as numeric feature"""
        region_scores = {
            'US': 0.9,
            'EU': 0.8,
            'APAC': 0.7,
            'LATAM': 0.6,
            'MEA': 0.5,
            'India': 0.6
        }
        return region_scores.get(region, 0.5)
    
    def _encode_preferred_channel(self, channel: str) -> float:
        """Encode preferred channel as numeric feature"""
        channel_scores = {
            'Email': 0.8,
            'Call': 0.9,
            'Web': 0.6,
            'Social': 0.5,
            'SMS': 0.7,
            'Ads': 0.4
        }
        return channel_scores.get(channel, 0.5)
    
    def _calculate_engagement_velocity(self, interactions_df: pd.DataFrame) -> float:
        """Calculate how quickly lead engages"""
        if len(interactions_df) < 2:
            return 0.0
        
        time_diff = (interactions_df['timestamp'].max() - interactions_df['timestamp'].min()).total_seconds()
        if time_diff == 0:
            return 1.0
        
        velocity = len(interactions_df) / (time_diff / 3600)  # Interactions per hour
        return min(1.0, velocity / 10.0)  # Normalize to 0-1
    
    def _calculate_channel_diversity(self, interactions_df: pd.DataFrame) -> float:
        """Calculate diversity of channels used"""
        if len(interactions_df) == 0:
            return 0.0
        
        unique_channels = interactions_df['channel'].nunique()
        return min(1.0, unique_channels / 6.0)  # Normalize (max 6 channels)
    
    def _calculate_response_rate(self, interactions_df: pd.DataFrame) -> float:
        """Calculate response rate to outreach"""
        if len(interactions_df) == 0:
            return 0.0
        
        outbound_actions = ['email_sent', 'call_made', 'sms_sent']
        inbound_actions = ['email_reply', 'call_answered', 'website_visit']
        
        outbound_count = len(interactions_df[interactions_df['event_type'].isin(outbound_actions)])
        inbound_count = len(interactions_df[interactions_df['event_type'].isin(inbound_actions)])
        
        if outbound_count == 0:
            return 0.0
        
        return inbound_count / outbound_count
    
    def _calculate_session_duration(self, interactions_df: pd.DataFrame) -> float:
        """Calculate average session duration"""
        if len(interactions_df) == 0:
            return 0.0
        
        # Group by conversation/session and calculate durations
        web_sessions = interactions_df[interactions_df['channel'] == 'Web']
        if len(web_sessions) < 2:
            return 0.0
        
        # Simple approximation - could be more sophisticated
        avg_duration = (web_sessions['timestamp'].max() - web_sessions['timestamp'].min()).total_seconds() / 60
        return min(1.0, avg_duration / 30.0)  # Normalize to 0-1 (max 30 min)
    
    def _calculate_recency_score(self, lead: pd.Series) -> float:
        """Calculate recency score based on last activity"""
        try:
            last_active = pd.to_datetime(lead['last_active_at'])
            days_since_activity = (datetime.now() - last_active).days
            
            # Exponential decay - more recent is better
            return np.exp(-days_since_activity / 7.0)  # Half-life of 7 days
            
        except Exception:
            return 0.5  # Default neutral score
    
    def _calculate_time_to_first_interaction(self, lead: pd.Series, interactions_df: pd.DataFrame) -> float:
        """Calculate time from lead creation to first interaction"""
        try:
            if len(interactions_df) == 0:
                return 0.0
            
            created_at = pd.to_datetime(lead['created_at'])
            first_interaction = interactions_df['timestamp'].min()
            
            hours_to_interaction = (first_interaction - created_at).total_seconds() / 3600
            
            # Score: faster is better (up to 24 hours)
            return max(0.0, 1.0 - (hours_to_interaction / 24.0))
            
        except Exception:
            return 0.5
    
    async def process_lead(self, lead_id: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Core lead processing: analyze, score, and categorize lead
        """
        try:
            await self.update_state(AgentState.PROCESSING)
            
            self.logger.info(f"Processing lead: {lead_id}")
            
            # Get comprehensive lead context
            lead_context = self.data_loader.get_lead_context(lead_id)
            
            if not lead_context.get('lead_info'):
                raise ValueError(f"Lead {lead_id} not found in dataset")
            
            # Get memory context for pattern recognition
            memory_context = self.memory_system.get_comprehensive_context(lead_id)
            
            # Perform multi-dimensional analysis
            analysis_result = await self._analyze_lead(lead_context, memory_context)
            
            # Generate AI-powered insights using Gemini
            ai_analysis = self.gemini_client.generate_lead_analysis(lead_context)
            
            # Combine rule-based and AI analysis
            final_result = await self._combine_analyses(analysis_result, ai_analysis, lead_context)
            
            # Record successful analysis in episodic memory
            if final_result.get('confidence', 0) >= self.confidence_threshold:
                await self._record_successful_pattern(lead_id, final_result, lead_context)
            
            # Determine next action based on result
            next_action = await self._determine_next_action(final_result, lead_context)
            
            # Update lead profile in long-term memory
            await self._update_lead_memory(lead_id, final_result, lead_context)
            
            await self.update_state(AgentState.IDLE)
            
            self.logger.info(f"Lead {lead_id} processed successfully: {final_result.get('triage_category')} (score: {final_result.get('lead_score')})")
            
            return {
                **final_result,
                'next_action': next_action,
                'processed_by': self.agent_id,
                'processed_at': datetime.now(),
                'lead_id': lead_id
            }
            
        except Exception as e:
            self.logger.error(f"Error processing lead {lead_id}: {e}")
            await self.update_state(AgentState.ERROR)
            
            return {
                'error': str(e),
                'lead_id': lead_id,
                'processed_by': self.agent_id,
                'processed_at': datetime.now(),
                'success': False
            }
    
    async def _analyze_lead(self, lead_context: Dict[str, Any], memory_context: Dict[str, Any]) -> Dict[str, Any]:
        """Perform rule-based lead analysis"""
        
        lead_info = lead_context['lead_info']
        interactions = lead_context.get('interactions', [])
        
        # Extract features for ML model
        leads_df = self.data_loader.get_leads_data()
        interactions_df = self.data_loader.get_interactions_data()
        conversions_df = self.data_loader.get_conversions_data()
        
        lead_row = leads_df[leads_df['lead_id'] == lead_info['lead_id']].iloc[0]
        feature_vector = self._extract_lead_features(lead_row, interactions_df, conversions_df)
        
        # Calculate rule-based score
        rule_based_score = self._calculate_rule_based_score(lead_info, interactions)
        
        # ML-based score (if model is available)
        ml_score = rule_based_score  # Default fallback
        confidence = 0.6
        
        if self.scoring_model is not None and feature_vector is not None:
            try:
                feature_vector_scaled = self.scaler.transform([feature_vector])
                ml_probability = self.scoring_model.predict_proba(feature_vector_scaled)[0]
                ml_score = ml_probability[1] * 100  # Probability of being high-quality * 100
                confidence = max(ml_probability)  # Confidence is the max probability
            except Exception as e:
                self.logger.error(f"Error in ML scoring: {e}")
        
        # Combine scores
        final_score = (rule_based_score * 0.4 + ml_score * 0.6)
        
        # Determine category based on score
        if final_score >= self.score_threshold_campaign_qualified:
            category = "Campaign Qualified"
        elif final_score >= 50:
            category = "General Inquiry"
        else:
            category = "Cold Lead"
        
        # Look for similar patterns in episodic memory
        similar_episodes = self.memory_system.episodic.find_similar_episodes(
            f"lead_triage_{lead_info.get('industry', 'general')}"
        )
        
        return {
            'lead_score': round(final_score, 2),
            'triage_category': category,
            'confidence': round(confidence, 2),
            'rule_based_score': round(rule_based_score, 2),
            'ml_score': round(ml_score, 2),
            'similar_patterns': similar_episodes[:3],  # Top 3 similar patterns
            'risk_factors': self._identify_risk_factors(lead_info, interactions),
            'opportunities': self._identify_opportunities(lead_info, interactions),
            'next_actions': self._generate_next_actions(category, lead_info)
        }
    
    def _calculate_rule_based_score(self, lead_info: Dict[str, Any], interactions: List[Dict[str, Any]]) -> float:
        """Calculate lead score using business rules"""
        
        score = 50.0  # Base score
        
        # Company size scoring
        company_size = lead_info.get('company_size', '')
        size_scores = {
            '5000+': 25,
            '1001-5000': 20,
            '201-1000': 15,
            '51-200': 10,
            '11-50': 5,
            '1-10': 0
        }
        score += size_scores.get(company_size, 0)
        
        # Industry scoring
        industry = lead_info.get('industry', '')
        industry_scores = {
            'SaaS': 20,
            'HealthTech': 15,
            'Manufacturing': 10,
            'Retail': 10,
            'Media': 5
        }
        score += industry_scores.get(industry, 0)
        
        # Persona scoring
        persona = lead_info.get('persona', '')
        persona_scores = {
            'Founder': 15,
            'CMO': 12,
            'Marketing Manager': 8,
            'Sales Lead': 5,
            'Procurement': 3,
            'Engineer': 1
        }
        score += persona_scores.get(persona, 0)
        
        # Engagement scoring
        positive_interactions = sum(1 for i in interactions if i.get('outcome') == 'positive')
        score += min(15, positive_interactions * 3)
        
        # Channel preference scoring
        preferred_channel = lead_info.get('preferred_channel', '')
        channel_scores = {
            'Call': 10,
            'Email': 8,
            'Web': 5,
            'Social': 3,
            'SMS': 5,
            'Ads': 2
        }
        score += channel_scores.get(preferred_channel, 0)
        
        # Recency scoring
        try:
            last_active = pd.to_datetime(lead_info.get('last_active_at'))
            days_since_activity = (datetime.now() - last_active).days
            if days_since_activity <= 7:
                score += 10
            elif days_since_activity <= 30:
                score += 5
        except Exception:
            pass
        
        # GDPR consent
        if lead_info.get('gdpr_consent'):
            score += 5
        
        return min(100, max(0, score))
    
    def _identify_risk_factors(self, lead_info: Dict[str, Any], interactions: List[Dict[str, Any]]) -> List[str]:
        """Identify potential risk factors"""
        risks = []
        
        # Low engagement
        if len(interactions) == 0:
            risks.append("No interactions recorded")
        elif len([i for i in interactions if i.get('outcome') == 'positive']) == 0:
            risks.append("No positive interactions")
        
        # Negative indicators
        negative_outcomes = len([i for i in interactions if i.get('outcome') == 'negative'])
        if negative_outcomes > 2:
            risks.append("Multiple negative interactions")
        
        # Small company size
        if lead_info.get('company_size') in ['1-10', '11-50']:
            risks.append("Small company size may indicate limited budget")
        
        # No GDPR consent
        if not lead_info.get('gdpr_consent'):
            risks.append("No GDPR consent - limited communication options")
        
        # Inactive lead
        try:
            last_active = pd.to_datetime(lead_info.get('last_active_at'))
            days_since_activity = (datetime.now() - last_active).days
            if days_since_activity > 30:
                risks.append("Lead inactive for over 30 days")
        except Exception:
            risks.append("Unknown last activity date")
        
        return risks
    
    def _identify_opportunities(self, lead_info: Dict[str, Any], interactions: List[Dict[str, Any]]) -> List[str]:
        """Identify potential opportunities"""
        opportunities = []
        
        # High-value indicators
        if lead_info.get('company_size') in ['1001-5000', '5000+']:
            opportunities.append("Large company with significant budget potential")
        
        if lead_info.get('persona') in ['Founder', 'CMO']:
            opportunities.append("Senior decision-maker persona")
        
        if lead_info.get('industry') in ['SaaS', 'HealthTech']:
            opportunities.append("High-conversion industry segment")
        
        # Engagement opportunities
        positive_interactions = len([i for i in interactions if i.get('outcome') == 'positive'])
        if positive_interactions > 3:
            opportunities.append("Strong engagement history")
        
        # Channel preferences
        if lead_info.get('preferred_channel') in ['Call', 'Email']:
            opportunities.append("Prefers direct communication channels")
        
        # Recent activity
        try:
            last_active = pd.to_datetime(lead_info.get('last_active_at'))
            days_since_activity = (datetime.now() - last_active).days
            if days_since_activity <= 7:
                opportunities.append("Recent activity indicates current interest")
        except Exception:
            pass
        
        return opportunities
    
    def _generate_next_actions(self, category: str, lead_info: Dict[str, Any]) -> List[str]:
        """Generate recommended next actions based on triage category"""
        
        actions = []
        
        if category == "Campaign Qualified":
            actions.extend([
                "Hand off to Engagement Agent for immediate nurturing",
                "Schedule personalized outreach within 24 hours",
                "Prepare customized value proposition",
                "Set up tracking for conversion metrics"
            ])
            
        elif category == "General Inquiry":
            actions.extend([
                "Send educational content relevant to industry",
                "Schedule follow-up in 3-5 days",
                "Add to nurturing campaign",
                "Monitor engagement levels"
            ])
            
        else:  # Cold Lead
            actions.extend([
                "Add to long-term nurturing sequence",
                "Send industry-relevant content monthly",
                "Monitor for engagement increases",
                "Consider re-qualification in 90 days"
            ])
        
        # Add persona-specific actions
        persona = lead_info.get('persona', '')
        if persona in ['Founder', 'CMO']:
            actions.append("Focus on strategic business outcomes in messaging")
        elif persona in ['Marketing Manager', 'Sales Lead']:
            actions.append("Emphasize tactical benefits and ROI")
        
        return actions
    
    async def _combine_analyses(
        self, 
        rule_based: Dict[str, Any], 
        ai_analysis: Dict[str, Any],
        lead_context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Combine rule-based and AI-powered analyses"""
        
        # If AI analysis failed, use rule-based only
        if 'error' in ai_analysis:
            self.logger.warning(f"AI analysis failed, using rule-based only: {ai_analysis['error']}")
            return rule_based
        
        # Combine scores (weighted average)
        rule_score = rule_based.get('lead_score', 50)
        ai_score = ai_analysis.get('lead_score', 50)
        combined_score = (rule_score * 0.6 + ai_score * 0.4)
        
        # Use AI category if confidence is high, otherwise use rule-based
        ai_confidence = ai_analysis.get('confidence', 0)
        if ai_confidence >= 80:
            category = ai_analysis.get('triage_category', rule_based['triage_category'])
        else:
            category = rule_based['triage_category']
        
        # Combine insights
        combined_result = {
            'lead_score': round(combined_score, 2),
            'triage_category': category,
            'confidence': round((rule_based.get('confidence', 60) + ai_confidence) / 2, 2),
            'reasoning': ai_analysis.get('reasoning', 'Rule-based analysis'),
            'risk_factors': list(set(rule_based.get('risk_factors', []) + ai_analysis.get('risk_factors', []))),
            'opportunities': list(set(rule_based.get('opportunities', []) + ai_analysis.get('opportunities', []))),
            'next_actions': list(set(rule_based.get('next_actions', []) + ai_analysis.get('next_actions', []))),
            'rule_based_score': rule_based.get('lead_score'),
            'ai_score': ai_score,
            'similar_patterns': rule_based.get('similar_patterns', [])
        }
        
        return combined_result
    
    async def _determine_next_action(self, analysis_result: Dict[str, Any], lead_context: Dict[str, Any]) -> Dict[str, Any]:
        """Determine the next action for this lead"""
        
        category = analysis_result.get('triage_category')
        score = analysis_result.get('lead_score', 0)
        confidence = analysis_result.get('confidence', 0)
        
        # High-confidence, high-score leads go to Engagement Agent
        if category == "Campaign Qualified" and confidence >= self.confidence_threshold:
            return {
                'action_type': 'handoff',
                'target_agent': AgentType.ENGAGEMENT.value,
                'priority': 'high',
                'reasoning': f"High-quality lead (score: {score}, confidence: {confidence}%) ready for immediate engagement",
                'timeline': 'immediate'
            }
        
        # Medium-quality leads get standard nurturing
        elif category == "General Inquiry":
            return {
                'action_type': 'handoff',
                'target_agent': AgentType.ENGAGEMENT.value,
                'priority': 'medium',
                'reasoning': f"Medium-quality lead (score: {score}) suitable for nurturing campaign",
                'timeline': '24-48 hours'
            }
        
        # Low-quality leads go to long-term nurturing
        elif category == "Cold Lead":
            if score < 30:
                return {
                    'action_type': 'archive',
                    'target_agent': None,
                    'priority': 'low',
                    'reasoning': f"Very low-quality lead (score: {score}) - archive for future re-qualification",
                    'timeline': '90 days'
                }
            else:
                return {
                    'action_type': 'handoff',
                    'target_agent': AgentType.ENGAGEMENT.value,
                    'priority': 'low',
                    'reasoning': f"Low-quality lead (score: {score}) - add to long-term nurturing",
                    'timeline': '1 week'
                }
        
        # Handle edge cases
        if confidence < 0.5:
            return {
                'action_type': 'escalation',
                'target_agent': AgentType.MANAGER.value,
                'priority': 'medium',
                'reasoning': f"Low confidence in analysis ({confidence}%) - manual review needed",
                'timeline': '24 hours'
            }
        
        # Default action
        return {
            'action_type': 'handoff',
            'target_agent': AgentType.ENGAGEMENT.value,
            'priority': 'medium',
            'reasoning': "Standard processing flow",
            'timeline': '24 hours'
        }
    
    async def _record_successful_pattern(
        self, 
        lead_id: str, 
        result: Dict[str, Any], 
        lead_context: Dict[str, Any]
    ):
        """Record successful triage patterns in episodic memory"""
        try:
            lead_info = lead_context['lead_info']
            scenario = f"lead_triage_{lead_info.get('industry', 'general')}_{result['triage_category'].lower().replace(' ', '_')}"
            
            action_sequence = [
                {'action': 'data_analysis', 'features_extracted': len(lead_context.get('interactions', []))},
                {'action': 'scoring', 'rule_score': result.get('rule_based_score'), 'ai_score': result.get('ai_score')},
                {'action': 'categorization', 'category': result['triage_category'], 'confidence': result['confidence']}
            ]
            
            # Calculate outcome score based on confidence and historical success
            outcome_score = min(1.0, result['confidence'] / 100.0)
            
            episode_id = f"triage_{lead_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            episode = {
                'episode_id': episode_id,
                'scenario': scenario,
                'action_sequence': action_sequence,
                'outcome_score': outcome_score,
                'notes': f"Successfully triaged {lead_info.get('industry')} lead with {result['confidence']}% confidence"
            }
            
            self.memory_system.episodic.store(episode_id, episode)
            
            self.logger.info(f"Recorded successful triage pattern for {lead_id}")
            
        except Exception as e:
            self.logger.error(f"Error recording successful pattern: {e}")
    
    async def _update_lead_memory(
        self, 
        lead_id: str, 
        result: Dict[str, Any], 
        lead_context: Dict[str, Any]
    ):
        """Update long-term memory with lead analysis results"""
        try:
            # Get existing profile or create new one
            profile = self.memory_system.long_term.get_lead_profile(lead_id)
            
            # Update with triage results
            profile.update({
                'last_triage_score': result['lead_score'],
                'last_triage_category': result['triage_category'],
                'last_triage_confidence': result['confidence'],
                'triage_history': profile.get('triage_history', []) + [{
                    'timestamp': datetime.now(),
                    'score': result['lead_score'],
                    'category': result['triage_category'],
                    'confidence': result['confidence']
                }],
                'risk_factors': result.get('risk_factors', []),
                'opportunities': result.get('opportunities', [])
            })
            
            # Keep only last 10 triage records
            if len(profile['triage_history']) > 10:
                profile['triage_history'] = profile['triage_history'][-10:]
            
            # Store updated profile
            self.memory_system.long_term.store(lead_id, profile)
            
        except Exception as e:
            self.logger.error(f"Error updating lead memory: {e}")
    
    async def handle_escalation(self, escalation_context: Dict[str, Any]) -> Dict[str, Any]:
        """Handle escalated leads that require manual review"""
        try:
            self.logger.info("Handling escalated lead for manual review")
            
            lead_id = escalation_context.get('lead_id')
            escalation_reason = escalation_context.get('escalation_reason', 'Unknown')
            
            # Prepare comprehensive review package
            review_package = {
                'lead_id': lead_id,
                'escalation_reason': escalation_reason,
                'escalated_by': self.agent_id,
                'escalated_at': datetime.now(),
                'lead_context': self.data_loader.get_lead_context(lead_id) if lead_id else {},
                'memory_context': self.memory_system.get_comprehensive_context(lead_id) if lead_id else {},
                'recommended_actions': [
                    "Manual review of lead qualification criteria",
                    "Review similar historical cases",
                    "Consider updating triage rules",
                    "Provide feedback to improve AI model"
                ]
            }
            
            # Store escalation in memory for learning
            escalation_key = f"escalation_{lead_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            self.memory_system.short_term.store(escalation_key, review_package)
            
            return {
                'status': 'escalated',
                'review_package': review_package,
                'next_steps': 'Manual review required',
                'handled_by': self.agent_id
            }
            
        except Exception as e:
            self.logger.error(f"Error handling escalation: {e}")
            return {'error': str(e), 'status': 'escalation_failed'}
    
    async def retrain_model(self) -> Dict[str, Any]:
        """Retrain the lead scoring model with latest data"""
        try:
            self.logger.info("Retraining lead scoring model")
            
            # Load latest data
            leads_df = self.data_loader.get_leads_data()
            interactions_df = self.data_loader.get_interactions_data()
            conversions_df = self.data_loader.get_conversions_data()
            
            # Prepare training data
            features, labels = self._prepare_training_data(leads_df, interactions_df, conversions_df)
            
            if len(features) > 10:  # Minimum training samples
                # Retrain model
                self.scoring_model = RandomForestClassifier(
                    n_estimators=100,
                    max_depth=10,
                    random_state=42
                )
                
                features_scaled = self.scaler.fit_transform(features)
                self.scoring_model.fit(features_scaled, labels)
                
                # Calculate accuracy metrics
                train_score = self.scoring_model.score(features_scaled, labels)
                
                self.logger.info(f"Model retrained successfully. Training accuracy: {train_score:.3f}")
                
                return {
                    'status': 'success',
                    'training_samples': len(features),
                    'training_accuracy': train_score,
                    'retrained_at': datetime.now()
                }
            else:
                return {
                    'status': 'insufficient_data',
                    'training_samples': len(features),
                    'minimum_required': 10
                }
                
        except Exception as e:
            self.logger.error(f"Error retraining model: {e}")
            return {'status': 'error', 'error': str(e)}
    
    def get_triage_statistics(self) -> Dict[str, Any]:
        """Get triage performance statistics"""
        try:
            leads_df = self.data_loader.get_leads_data()
            
            stats = {
                'total_leads': len(leads_df),
                'triage_distribution': leads_df['triage_category'].value_counts().to_dict(),
                'average_score': leads_df['lead_score'].mean(),
                'score_distribution': {
                    'high': len(leads_df[leads_df['lead_score'] >= 70]),
                    'medium': len(leads_df[(leads_df['lead_score'] >= 40) & (leads_df['lead_score'] < 70)]),
                    'low': len(leads_df[leads_df['lead_score'] < 40])
                },
                'conversion_rates_by_category': {},
                'agent_performance': self.get_performance_metrics()
            }
            
            # Calculate conversion rates
            conversions_df = self.data_loader.get_conversions_data()
            converted_leads = set(conversions_df['lead_id'])
            
            for category in leads_df['triage_category'].unique():
                category_leads = set(leads_df[leads_df['triage_category'] == category]['lead_id'])
                category_conversions = len(category_leads.intersection(converted_leads))
                conversion_rate = category_conversions / len(category_leads) if category_leads else 0
                stats['conversion_rates_by_category'][category] = round(conversion_rate, 3)
            
            return stats
            
        except Exception as e:
            self.logger.error(f"Error calculating triage statistics: {e}")
            return {'error': str(e)}