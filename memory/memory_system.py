from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import json
import logging
from datetime import datetime, timedelta
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from utils.data_loader import DataLoader
from utils.gemini_client import GeminiClient

logger = logging.getLogger(__name__)

class BaseMemory(ABC):
    """Abstract base class for memory systems"""
    
    def __init__(self, data_loader: DataLoader, gemini_client: GeminiClient):
        self.data_loader = data_loader
        self.gemini_client = gemini_client
        
    @abstractmethod
    def store(self, key: str, value: Dict[str, Any]) -> bool:
        """Store memory entry"""
        pass
        
    @abstractmethod
    def retrieve(self, key: str) -> Optional[Dict[str, Any]]:
        """Retrieve memory entry"""
        pass
        
    @abstractmethod
    def search(self, query: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Search memory entries"""
        pass

class ShortTermMemory(BaseMemory):
    """Short-term memory for active conversations and temporary lead states"""
    
    def __init__(self, data_loader: DataLoader, gemini_client: GeminiClient):
        super().__init__(data_loader, gemini_client)
        self._active_memory = {}
        self._load_existing_data()
        
    def _load_existing_data(self):
        """Load existing short-term memory data"""
        try:
            df = self.data_loader.get_memory_data("short_term")
            for _, row in df.iterrows():
                key = f"{row['conversation_id']}_{row['lead_id']}"
                self._active_memory[key] = {
                    'conversation_id': row['conversation_id'],
                    'lead_id': row['lead_id'],
                    'last_utterance_summary': row['last_utterance_summary'],
                    'active_intent': row['active_intent'],
                    'slots': row.get('slots', {}),
                    'expires_at': pd.to_datetime(row['expires_at']),
                    'created_at': datetime.now()
                }
        except Exception as e:
            logger.error(f"Error loading short-term memory: {e}")
    
    def store(self, key: str, value: Dict[str, Any]) -> bool:
        """Store short-term memory entry with TTL"""
        try:
            # Set expiry time if not provided
            if 'expires_at' not in value:
                value['expires_at'] = datetime.now() + timedelta(hours=24)
            
            value['created_at'] = datetime.now()
            self._active_memory[key] = value
            logger.info(f"Stored short-term memory for {key}")
            return True
        except Exception as e:
            logger.error(f"Error storing short-term memory: {e}")
            return False
    
    def retrieve(self, key: str) -> Optional[Dict[str, Any]]:
        """Retrieve short-term memory entry"""
        if key in self._active_memory:
            entry = self._active_memory[key]
            # Check if expired
            if entry.get('expires_at', datetime.now()) > datetime.now():
                return entry
            else:
                # Remove expired entry
                del self._active_memory[key]
        return None
    
    def search(self, query: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Search short-term memory entries"""
        results = []
        for key, entry in self._active_memory.items():
            # Check if expired
            if entry.get('expires_at', datetime.now()) <= datetime.now():
                continue
                
            match = True
            for q_key, q_value in query.items():
                if q_key in entry and entry[q_key] != q_value:
                    match = False
                    break
            
            if match:
                results.append(entry)
        
        return results
    
    def get_conversation_context(self, conversation_id: str) -> Dict[str, Any]:
        """Get full conversation context"""
        results = self.search({'conversation_id': conversation_id})
        if results:
            return results[0]
        return {}
    
    def cleanup_expired(self) -> int:
        """Remove expired entries and return count"""
        expired_keys = []
        for key, entry in self._active_memory.items():
            if entry.get('expires_at', datetime.now()) <= datetime.now():
                expired_keys.append(key)
        
        for key in expired_keys:
            del self._active_memory[key]
        
        logger.info(f"Cleaned up {len(expired_keys)} expired short-term memory entries")
        return len(expired_keys)

class LongTermMemory(BaseMemory):
    """Long-term memory for persistent customer profiles and preferences"""
    
    def __init__(self, data_loader: DataLoader, gemini_client: GeminiClient):
        super().__init__(data_loader, gemini_client)
        self._persistent_memory = {}
        self._load_existing_data()
        
    def _load_existing_data(self):
        """Load existing long-term memory data"""
        try:
            df = self.data_loader.get_memory_data("long_term")
            for _, row in df.iterrows():
                key = row['lead_id']
                self._persistent_memory[key] = {
                    'lead_id': row['lead_id'],
                    'region': row['region'],
                    'industry': row['industry'],
                    'rfm_score': row['rfm_score'],
                    'preferences': row.get('preferences', {}),
                    'last_updated_at': pd.to_datetime(row['last_updated_at']),
                    'interaction_history_summary': None  # Lazy load when needed
                }
        except Exception as e:
            logger.error(f"Error loading long-term memory: {e}")
    
    def _generate_interaction_summary(self, lead_id: str) -> Dict[str, Any]:
        """Generate interaction summary for lead"""
        try:
            interactions_df = self.data_loader.get_interactions_data()
            lead_mask = interactions_df['lead_id'].eq(lead_id)
            lead_interactions = interactions_df[lead_mask]
            
            if lead_interactions.empty:
                return {}
            
            positive_mask = lead_interactions['outcome'].eq('positive')
            summary = {
                'total_interactions': len(lead_interactions),
                'channels_used': lead_interactions['channel'].unique().tolist(),
                'most_active_channel': lead_interactions['channel'].mode().iloc[0],
                'positive_outcomes': len(lead_interactions[positive_mask]),
                'last_interaction': lead_interactions['timestamp'].max(),
                'engagement_score': self._calculate_engagement_score(lead_interactions)
            }
            
            return summary
        except Exception as e:
            logger.error(f"Error generating interaction summary for {lead_id}: {e}")
            return {}
    
    def _calculate_engagement_score(self, interactions_df: pd.DataFrame) -> float:
        """Calculate engagement score based on interactions"""
        if interactions_df.empty:
            return 0.0
        
        # Weight different outcomes
        outcome_weights = {
            'positive': 1.0,
            'neutral': 0.5,
            'negative': -0.5,
            'unsubscribe': -1.0
        }
        
        total_score = 0
        for _, interaction in interactions_df.iterrows():
            outcome = interaction.get('outcome', 'neutral')
            weight = outcome_weights.get(outcome, 0)
            total_score += weight
        
        # Normalize by total interactions
        return max(0, min(1, total_score / len(interactions_df)))
    
    def store(self, key: str, value: Dict[str, Any]) -> bool:
        """Store long-term memory entry"""
        try:
            value['last_updated_at'] = datetime.now()
            
            # If updating existing entry, preserve some historical data
            if key in self._persistent_memory:
                existing = self._persistent_memory[key]
                value['created_at'] = existing.get('created_at', datetime.now())
                value['update_count'] = existing.get('update_count', 0) + 1
            else:
                value['created_at'] = datetime.now()
                value['update_count'] = 1
            
            self._persistent_memory[key] = value
            logger.info(f"Stored long-term memory for {key}")
            return True
        except Exception as e:
            logger.error(f"Error storing long-term memory: {e}")
            return False
    
    def retrieve(self, key: str) -> Optional[Dict[str, Any]]:
        """Retrieve long-term memory entry"""
        return self._persistent_memory.get(key)
    
    def search(self, query: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Search long-term memory entries"""
        results = []
        for key, entry in self._persistent_memory.items():
            match = True
            for q_key, q_value in query.items():
                if q_key in entry:
                    if isinstance(q_value, list):
                        if entry[q_key] not in q_value:
                            match = False
                            break
                    elif entry[q_key] != q_value:
                        match = False
                        break
                else:
                    match = False
                    break
            
            if match:
                results.append(entry)
        
        return results
    
    def get_lead_profile(self, lead_id: str) -> Dict[str, Any]:
        """Get comprehensive lead profile"""
        profile = self.retrieve(lead_id)
        if not profile:
            # Create new profile
            profile = self._create_new_profile(lead_id)
            self.store(lead_id, profile)
        
        # Generate interaction summary lazily if not already present
        if profile and profile.get('interaction_history_summary') is None:
            profile['interaction_history_summary'] = self._generate_interaction_summary(lead_id)
        
        return profile
    
    def _create_new_profile(self, lead_id: str) -> Dict[str, Any]:
        """Create new lead profile from available data"""
        try:
            leads_df = self.data_loader.get_leads_data()
            lead_info = leads_df[leads_df['lead_id'] == lead_id].iloc[0]
            
            profile = {
                'lead_id': lead_id,
                'region': lead_info['region'],
                'industry': lead_info['industry'],
                'rfm_score': 0.5,  # Default neutral score
                'preferences': {
                    'preferred_channel': lead_info['preferred_channel'],
                    'contact_time': 'business_hours',
                    'communication_frequency': 'medium'
                },
                'interaction_history_summary': self._generate_interaction_summary(lead_id)
            }
            
            return profile
        except Exception as e:
            logger.error(f"Error creating profile for {lead_id}: {e}")
            return {'lead_id': lead_id, 'rfm_score': 0.5, 'preferences': {}}

class EpisodicMemory(BaseMemory):
    """Episodic memory for successful patterns and playbooks"""
    
    def __init__(self, data_loader: DataLoader, gemini_client: GeminiClient):
        super().__init__(data_loader, gemini_client)
        self._episodes = {}
        self._load_existing_data()
        
    def _load_existing_data(self):
        """Load existing episodic memory data"""
        try:
            df = self.data_loader.get_memory_data("episodic")
            for _, row in df.iterrows():
                key = row['episode_id']
                self._episodes[key] = {
                    'episode_id': row['episode_id'],
                    'scenario': row['scenario'],
                    'action_sequence': row.get('action_sequence', []),
                    'outcome_score': row['outcome_score'],
                    'notes': row['notes'],
                    'created_at': datetime.now()
                }
        except Exception as e:
            logger.error(f"Error loading episodic memory: {e}")
    
    def store(self, key: str, value: Dict[str, Any]) -> bool:
        """Store episodic memory entry"""
        try:
            value['created_at'] = datetime.now()
            self._episodes[key] = value
            logger.info(f"Stored episodic memory for {key}")
            return True
        except Exception as e:
            logger.error(f"Error storing episodic memory: {e}")
            return False
    
    def retrieve(self, key: str) -> Optional[Dict[str, Any]]:
        """Retrieve episodic memory entry"""
        return self._episodes.get(key)
    
    def search(self, query: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Search episodic memory entries"""
        results = []
        for key, episode in self._episodes.items():
            match = True
            for q_key, q_value in query.items():
                if q_key in episode:
                    if isinstance(q_value, str) and isinstance(episode[q_key], str):
                        if q_value.lower() not in episode[q_key].lower():
                            match = False
                            break
                    elif episode[q_key] != q_value:
                        match = False
                        break
                else:
                    match = False
                    break
            
            if match:
                results.append(episode)
        
        # Sort by outcome score (best first)
        results.sort(key=lambda x: x.get('outcome_score', 0), reverse=True)
        return results
    
    def find_similar_episodes(self, current_scenario: str, min_score: float = 0.7) -> List[Dict[str, Any]]:
        """Find similar successful episodes"""
        similar_episodes = []
        
        for episode in self._episodes.values():
            if episode.get('outcome_score', 0) >= min_score:
                scenario_similarity = self._calculate_scenario_similarity(
                    current_scenario, 
                    episode.get('scenario', '')
                )
                if scenario_similarity >= 0.6:
                    episode_copy = episode.copy()
                    episode_copy['similarity_score'] = scenario_similarity
                    similar_episodes.append(episode_copy)
        
        # Sort by combination of outcome score and similarity
        similar_episodes.sort(
            key=lambda x: (x.get('outcome_score', 0) + x.get('similarity_score', 0)) / 2,
            reverse=True
        )
        
        return similar_episodes[:5]  # Return top 5
    
    def _calculate_scenario_similarity(self, scenario1: str, scenario2: str) -> float:
        """Calculate similarity between two scenarios"""
        try:
            # Simple word-based similarity
            words1 = set(scenario1.lower().split())
            words2 = set(scenario2.lower().split())
            
            if not words1 or not words2:
                return 0.0
            
            intersection = words1.intersection(words2)
            union = words1.union(words2)
            
            return len(intersection) / len(union)
        except Exception as e:
            logger.error(f"Error calculating scenario similarity: {e}")
            return 0.0
    
    def get_best_practices(self, scenario_type: str) -> List[Dict[str, Any]]:
        """Get best practices for a scenario type"""
        best_practices = self.search({'scenario': scenario_type})
        
        # Filter for high-performing episodes
        high_performers = [ep for ep in best_practices if ep.get('outcome_score', 0) >= 0.8]
        
        return high_performers[:10]  # Return top 10

class SemanticMemory(BaseMemory):
    """Semantic memory using knowledge graph for domain reasoning"""
    
    def __init__(self, data_loader: DataLoader, gemini_client: GeminiClient):
        super().__init__(data_loader, gemini_client)
        self._knowledge_graph = {}
        self._load_existing_data()
        
    def _load_existing_data(self):
        """Load existing knowledge graph data"""
        try:
            df = self.data_loader.get_semantic_kg_data()
            for _, row in df.iterrows():
                subject = row['subject']
                predicate = row['predicate']
                obj = row['object']
                weight = row['weight']
                
                if subject not in self._knowledge_graph:
                    self._knowledge_graph[subject] = {}
                
                if predicate not in self._knowledge_graph[subject]:
                    self._knowledge_graph[subject][predicate] = []
                
                self._knowledge_graph[subject][predicate].append({
                    'object': obj,
                    'weight': weight,
                    'source': row.get('source', 'unknown')
                })
        except Exception as e:
            logger.error(f"Error loading semantic memory: {e}")
    
    def store(self, key: str, value: Dict[str, Any]) -> bool:
        """Store knowledge graph relationship"""
        try:
            subject = value['subject']
            predicate = value['predicate']
            obj = value['object']
            weight = value.get('weight', 1.0)
            source = value.get('source', 'user_input')
            
            if subject not in self._knowledge_graph:
                self._knowledge_graph[subject] = {}
            
            if predicate not in self._knowledge_graph[subject]:
                self._knowledge_graph[subject][predicate] = []
            
            self._knowledge_graph[subject][predicate].append({
                'object': obj,
                'weight': weight,
                'source': source,
                'created_at': datetime.now()
            })
            
            logger.info(f"Stored semantic relationship: {subject} -> {predicate} -> {obj}")
            return True
        except Exception as e:
            logger.error(f"Error storing semantic memory: {e}")
            return False
    
    def retrieve(self, key: str) -> Optional[Dict[str, Any]]:
        """Retrieve all relationships for a subject"""
        return self._knowledge_graph.get(key, {})
    
    def search(self, query: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Search knowledge graph"""
        results = []
        subject = query.get('subject')
        predicate = query.get('predicate')
        obj = query.get('object')
        
        for subj, predicates in self._knowledge_graph.items():
            if subject and subject != subj:
                continue
                
            for pred, objects in predicates.items():
                if predicate and predicate != pred:
                    continue
                    
                for obj_info in objects:
                    if obj and obj != obj_info['object']:
                        continue
                    
                    results.append({
                        'subject': subj,
                        'predicate': pred,
                        'object': obj_info['object'],
                        'weight': obj_info['weight'],
                        'source': obj_info['source']
                    })
        
        return results
    
    def get_related_concepts(self, concept: str, max_depth: int = 2) -> List[Dict[str, Any]]:
        """Get concepts related to the given concept"""
        related = []
        visited = set()
        
        def explore(current_concept, depth):
            if depth > max_depth or current_concept in visited:
                return
            
            visited.add(current_concept)
            
            if current_concept in self._knowledge_graph:
                for predicate, objects in self._knowledge_graph[current_concept].items():
                    for obj_info in objects:
                        related.append({
                            'from_concept': current_concept,
                            'relationship': predicate,
                            'to_concept': obj_info['object'],
                            'weight': obj_info['weight'],
                            'depth': depth
                        })
                        
                        if depth < max_depth:
                            explore(obj_info['object'], depth + 1)
        
        explore(concept, 0)
        
        # Sort by weight and depth
        related.sort(key=lambda x: (x['weight'], -x['depth']), reverse=True)
        return related
    
    def reason_about_query(self, query: str) -> Dict[str, Any]:
        """Use semantic reasoning to answer a query"""
        try:
            # Extract key concepts from query
            query_concepts = self._extract_concepts(query)
            
            # Find related knowledge
            relevant_knowledge = []
            for concept in query_concepts:
                related = self.get_related_concepts(concept, max_depth=2)
                relevant_knowledge.extend(related)
            
            # Use Gemini for reasoning
            reasoning_result = self.gemini_client.generate_semantic_reasoning(
                query, relevant_knowledge
            )
            
            return reasoning_result
        except Exception as e:
            logger.error(f"Error in semantic reasoning: {e}")
            return {"error": str(e)}
    
    def _extract_concepts(self, text: str) -> List[str]:
        """Extract key concepts from text"""
        # Simple keyword extraction - could be improved with NLP
        concepts = []
        words = text.lower().split()
        
        # Look for known concepts in the knowledge graph
        for word in words:
            if word in self._knowledge_graph:
                concepts.append(word)
        
        return concepts

class AdaptiveMemorySystem:
    """Orchestrates all memory systems with adaptive learning"""
    
    def __init__(self, data_loader: DataLoader, gemini_client: GeminiClient):
        self.data_loader = data_loader
        self.gemini_client = gemini_client
        
        # Initialize memory systems
        self.short_term = ShortTermMemory(data_loader, gemini_client)
        self.long_term = LongTermMemory(data_loader, gemini_client)
        self.episodic = EpisodicMemory(data_loader, gemini_client)
        self.semantic = SemanticMemory(data_loader, gemini_client)
        
        logger.info("Adaptive Memory System initialized")
    
    def consolidate_memories(self) -> Dict[str, Any]:
        """Consolidate memories across all systems"""
        consolidation_results = {}
        
        try:
            # Short-term to long-term consolidation
            st_data = list(self.short_term._active_memory.values())
            if st_data:
                st_consolidation = self.gemini_client.generate_memory_consolidation(
                    st_data, "short_term"
                )
                consolidation_results['short_term'] = st_consolidation
            
            # Episodic memory consolidation
            ep_data = list(self.episodic._episodes.values())
            if ep_data:
                ep_consolidation = self.gemini_client.generate_memory_consolidation(
                    ep_data[-50:], "episodic"  # Last 50 episodes
                )
                consolidation_results['episodic'] = ep_consolidation
            
            # Update long-term profiles based on recent interactions
            self._update_long_term_profiles()
            
            # Clean up expired short-term memories
            expired_count = self.short_term.cleanup_expired()
            consolidation_results['cleanup'] = {'expired_short_term': expired_count}
            
        except Exception as e:
            logger.error(f"Error in memory consolidation: {e}")
            consolidation_results['error'] = str(e)
        
        return consolidation_results
    
    def _update_long_term_profiles(self):
        """Update long-term profiles based on recent activity"""
        try:
            # Get recent interactions (last 7 days)
            interactions_df = self.data_loader.get_interactions_data()
            recent_cutoff = datetime.now() - timedelta(days=7)
            recent_interactions = interactions_df[interactions_df['timestamp'] > recent_cutoff]
            
            # Update profiles for active leads
            for lead_id in recent_interactions['lead_id'].unique():
                current_profile = self.long_term.get_lead_profile(lead_id)
                
                # Update interaction summary
                current_profile['interaction_history_summary'] = \
                    self.long_term._generate_interaction_summary(lead_id)
                
                # Store updated profile
                self.long_term.store(lead_id, current_profile)
                
        except Exception as e:
            logger.error(f"Error updating long-term profiles: {e}")
    
    def get_comprehensive_context(self, lead_id: str, conversation_id: Optional[str] = None) -> Dict[str, Any]:
        """Get comprehensive context from all memory systems"""
        context = {
            'lead_id': lead_id,
            'timestamp': datetime.now()
        }
        
        try:
            # Long-term profile
            context['long_term_profile'] = self.long_term.get_lead_profile(lead_id)
            
            # Short-term context
            if conversation_id:
                context['short_term_context'] = self.short_term.get_conversation_context(conversation_id)
            
            # Relevant episodes
            lead_info = self.data_loader.get_lead_context(lead_id)
            scenario = f"lead_engagement_{lead_info.get('lead_info', {}).get('industry', 'general')}"
            context['relevant_episodes'] = self.episodic.find_similar_episodes(scenario)
            
            # Semantic insights
            if lead_info.get('lead_info', {}).get('industry'):
                industry = lead_info['lead_info']['industry']
                context['semantic_insights'] = self.semantic.get_related_concepts(industry)
                
        except Exception as e:
            logger.error(f"Error building comprehensive context for {lead_id}: {e}")
            context['error'] = str(e)
        
        return context
    
    def learn_from_outcome(self, action_sequence: List[Dict[str, Any]], outcome_score: float, scenario: str):
        """Learn from interaction outcomes"""
        try:
            # Store successful patterns in episodic memory
            if outcome_score >= 0.7:  # Success threshold
                episode_id = f"ep_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{len(self.episodic._episodes)}"
                episode = {
                    'episode_id': episode_id,
                    'scenario': scenario,
                    'action_sequence': action_sequence,
                    'outcome_score': outcome_score,
                    'notes': f"Successful {scenario} with score {outcome_score}"
                }
                
                self.episodic.store(episode_id, episode)
                logger.info(f"Learned new successful pattern: {episode_id}")
        
        except Exception as e:
            logger.error(f"Error learning from outcome: {e}")
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """Get statistics about memory system usage"""
        stats = {
            'short_term_entries': len(self.short_term._active_memory),
            'long_term_profiles': len(self.long_term._persistent_memory),
            'episodic_episodes': len(self.episodic._episodes),
            'semantic_concepts': len(self.semantic._knowledge_graph),
            'timestamp': datetime.now()
        }
        
        # Calculate memory efficiency metrics
        try:
            # Short-term memory efficiency (non-expired entries)
            active_st = sum(1 for entry in self.short_term._active_memory.values()
                          if entry.get('expires_at', datetime.now()) > datetime.now())
            stats['short_term_active'] = active_st
            
            # Episodic memory quality (high-scoring episodes)
            high_quality_episodes = sum(1 for ep in self.episodic._episodes.values()
                                      if ep.get('outcome_score', 0) >= 0.8)
            stats['episodic_high_quality'] = high_quality_episodes
            
        except Exception as e:
            logger.error(f"Error calculating memory stats: {e}")
        
        return stats