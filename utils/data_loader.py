import pandas as pd
import json
from pathlib import Path
from typing import Dict, Any, Optional, List
from config import Config
import logging

logger = logging.getLogger(__name__)

class DataLoader:
    """Unified CSV processing and context preparation for Gemini API"""
    
    def __init__(self, dataset_path: Optional[Path] = None):
        self.dataset_path = dataset_path or Config.DATASET_PATH
        self._cache = {}
        
    def load_csv(self, filename: str, use_cache: bool = True) -> pd.DataFrame:
        """Load CSV file with optional caching"""
        if use_cache and filename in self._cache:
            return self._cache[filename]
            
        file_path = self.dataset_path / filename
        if not file_path.exists():
            raise FileNotFoundError(f"Dataset file not found: {file_path}")
            
        try:
            df = pd.read_csv(file_path)
            if use_cache:
                self._cache[filename] = df
            logger.info(f"Loaded {len(df)} records from {filename}")
            return df
        except Exception as e:
            logger.error(f"Error loading {filename}: {e}")
            raise
    
    def get_leads_data(self) -> pd.DataFrame:
        """Load and process leads data"""
        df = self.load_csv("leads.csv")
        # Parse JSON columns if they exist
        if 'metadata_json' in df.columns:
            df['metadata'] = df['metadata_json'].apply(
                lambda x: json.loads(x) if pd.notna(x) else {}
            )
        return df
    
    def get_interactions_data(self) -> pd.DataFrame:
        """Load and process interactions data"""
        df = self.load_csv("interactions.csv")
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        if 'metadata_json' in df.columns:
            df['metadata'] = df['metadata_json'].apply(
                lambda x: json.loads(x) if pd.notna(x) else {}
            )
        return df
    
    def get_campaigns_data(self) -> pd.DataFrame:
        """Load and process campaigns data"""
        df = self.load_csv("campaigns.csv")
        df['start_date'] = pd.to_datetime(df['start_date'])
        df['end_date'] = pd.to_datetime(df['end_date'])
        
        # Parse JSON columns
        json_columns = ['channel_mix', 'target_personas']
        for col in json_columns:
            if col in df.columns:
                def parse_json_safe(x):
                    try:
                        # Handle pandas Series and other array-like objects
                        if hasattr(x, '__iter__') and not isinstance(x, str):
                            return []
                        # Handle NaN values
                        if x is None or (hasattr(x, 'item') and pd.isna(x.item())):
                            return []
                        if not isinstance(x, str):
                            return []
                        return json.loads(x)
                    except (json.JSONDecodeError, TypeError, AttributeError):
                        return []
                
                df[col] = df[col].apply(parse_json_safe)
        return df
    
    def get_conversations_data(self) -> pd.DataFrame:
        """Load conversations data"""
        df = self.load_csv("conversations.csv")
        df['opened_at'] = pd.to_datetime(df['opened_at'])
        df['last_event_at'] = pd.to_datetime(df['last_event_at'])
        return df
    
    def get_conversions_data(self) -> pd.DataFrame:
        """Load conversions data"""
        df = self.load_csv("conversions.csv")
        df['converted_at'] = pd.to_datetime(df['converted_at'])
        return df
    
    def get_campaign_daily_data(self) -> pd.DataFrame:
        """Load daily campaign performance data"""
        df = self.load_csv("campaign_daily.csv")
        df['date'] = pd.to_datetime(df['date'])
        return df
    
    def get_segments_data(self) -> pd.DataFrame:
        """Load segments data with rule parsing"""
        df = self.load_csv("segments.csv")
        df['rules'] = df['rules_json'].apply(
            lambda x: json.loads(x) if pd.notna(x) else {}
        )
        return df
    
    def get_ab_variants_data(self) -> pd.DataFrame:
        """Load A/B testing variants data"""
        return self.load_csv("ab_variants.csv")
    
    def get_agent_actions_data(self) -> pd.DataFrame:
        """Load agent actions data"""
        df = self.load_csv("agent_actions.csv")
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['handoff_context'] = df['handoff_context_json'].apply(
            lambda x: json.loads(x) if pd.notna(x) else {}
        )
        return df
    
    def get_semantic_kg_data(self) -> pd.DataFrame:
        """Load semantic knowledge graph data"""
        return self.load_csv("semantic_kg_triples.csv")
    
    def get_memory_data(self, memory_type: str) -> pd.DataFrame:
        """Load memory data by type (short_term, long_term, episodic)"""
        filename = f"memory_{memory_type}.csv"
        df = self.load_csv(filename)
        
        if memory_type == "short_term" and 'slots_json' in df.columns:
            df['slots'] = df['slots_json'].apply(
                lambda x: json.loads(x) if pd.notna(x) else {}
            )
        elif memory_type == "long_term" and 'preferences_json' in df.columns:
            df['preferences'] = df['preferences_json'].apply(
                lambda x: json.loads(x) if pd.notna(x) else {}
            )
        elif memory_type == "episodic" and 'action_sequence_json' in df.columns:
            df['action_sequence'] = df['action_sequence_json'].apply(
                lambda x: json.loads(x) if pd.notna(x) else []
            )
        
        return df
    
    def get_transport_data(self, transport_type: str) -> pd.DataFrame:
        """Load transport monitoring data"""
        if transport_type == "websocket":
            filename = "transport_websocket_sessions.csv"
        elif transport_type == "http":
            filename = "transport_http_requests.csv"
        elif transport_type == "jsonrpc":
            filename = "mcp_jsonrpc_calls.csv"
        else:
            raise ValueError(f"Unknown transport type: {transport_type}")
        
        df = self.load_csv(filename)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df
    
    def get_security_auth_data(self) -> pd.DataFrame:
        """Load security authentication events"""
        df = self.load_csv("security_auth_events.csv")
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df
    
    def get_mcp_resource_access_data(self) -> pd.DataFrame:
        """Load MCP resource access data"""
        df = self.load_csv("mcp_resource_access.csv")
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df
    
    def get_lead_context(self, lead_id: str) -> Dict[str, Any]:
        """Get comprehensive context for a specific lead"""
        context = {}
        
        try:
            # Lead basic info
            leads_df = self.get_leads_data()
            lead_mask = leads_df['lead_id'].eq(lead_id)
            if lead_mask.any():
                lead_info = leads_df[lead_mask].iloc[0].to_dict()
                context['lead_info'] = lead_info
            
            # Interactions
            interactions_df = self.get_interactions_data()
            interactions_mask = interactions_df['lead_id'].eq(lead_id)
            lead_interactions = interactions_df[interactions_mask]
            context['interactions'] = lead_interactions.to_dict('records')
            
            # Conversations
            conversations_df = self.get_conversations_data()
            conversations_mask = conversations_df['lead_id'].eq(lead_id)
            lead_conversations = conversations_df[conversations_mask]
            context['conversations'] = lead_conversations.to_dict('records')
            
            # Memory data
            for memory_type in ['short_term', 'long_term']:
                memory_df = self.get_memory_data(memory_type)
                if 'lead_id' in memory_df.columns:
                    memory_mask = memory_df['lead_id'].eq(lead_id)
                    lead_memory = memory_df[memory_mask]
                    context[f'{memory_type}_memory'] = lead_memory.to_dict('records')
            
            # Conversions
            conversions_df = self.get_conversions_data()
            conversions_mask = conversions_df['lead_id'].eq(lead_id)
            lead_conversions = conversions_df[conversions_mask]
            if not lead_conversions.empty:
                context['conversions'] = lead_conversions.to_dict('records')
                
        except Exception as e:
            logger.error(f"Error building context for lead {lead_id}: {e}")
            
        return context
    
    def get_campaign_context(self, campaign_id: str) -> Dict[str, Any]:
        """Get comprehensive context for a specific campaign"""
        context = {}
        
        try:
            # Campaign basic info
            campaigns_df = self.get_campaigns_data()
            campaign_mask = campaigns_df['campaign_id'].eq(campaign_id)
            if campaign_mask.any():
                campaign_info = campaigns_df[campaign_mask].iloc[0].to_dict()
                context['campaign_info'] = campaign_info
            
            # Daily performance
            daily_df = self.get_campaign_daily_data()
            daily_mask = daily_df['campaign_id'].eq(campaign_id)
            campaign_daily = daily_df[daily_mask]
            context['daily_performance'] = campaign_daily.to_dict('records')
            
            # A/B variants
            variants_df = self.get_ab_variants_data()
            variants_mask = variants_df['campaign_id'].eq(campaign_id)
            campaign_variants = variants_df[variants_mask]
            context['ab_variants'] = campaign_variants.to_dict('records')
            
            # Associated leads
            leads_df = self.get_leads_data()
            leads_mask = leads_df['campaign_id'].eq(campaign_id)
            campaign_leads = leads_df[leads_mask]
            context['leads'] = campaign_leads.to_dict('records')
            
            # Conversions
            conversions_df = self.get_conversions_data()
            conversions_mask = conversions_df['campaign_id'].eq(campaign_id)
            campaign_conversions = conversions_df[conversions_mask]
            context['conversions'] = campaign_conversions.to_dict('records')
            
        except Exception as e:
            logger.error(f"Error building context for campaign {campaign_id}: {e}")
            import traceback
            logger.error(traceback.format_exc())
            
        return context
    
    def clear_cache(self):
        """Clear the data cache"""
        self._cache.clear()
        logger.info("Data cache cleared")