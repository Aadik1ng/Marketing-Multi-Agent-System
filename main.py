"""
Marketing Multi-Agent System with Adaptive Memory
Main entry point for the system
"""

import asyncio
import logging
import sys
from typing import Dict, Any, List
from datetime import datetime
from pathlib import Path

from config import Config
from utils.data_loader import DataLoader
from utils.gemini_client import GeminiClient
from memory.memory_system import AdaptiveMemorySystem
from communication.orchestrator import CommunicationOrchestrator

# Configure logging
logging.basicConfig(
    level=getattr(logging, Config.LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('marketing_agents.log')
    ]
)

logger = logging.getLogger(__name__)

class MarketingMultiAgentSystem:
    """
    Main system class for the Marketing Multi-Agent System
    """
    
    def __init__(self):
        self.data_loader = None
        self.gemini_client = None
        self.memory_system = None
        self.orchestrator = None
        self.initialized = False
    
    async def initialize(self) -> bool:
        """Initialize the complete system"""
        try:
            logger.info("Initializing Marketing Multi-Agent System")
            
            # Validate configuration
            if not Config.validate_config():
                logger.error("Configuration validation failed")
                return False
            
            # Initialize data loader
            self.data_loader = DataLoader(Config.DATASET_PATH)
            logger.info("Data loader initialized")
            
            # Initialize Gemini client
            self.gemini_client = GeminiClient(Config.GEMINI_API_KEY)
            logger.info("Gemini client initialized")
            
            # Initialize memory system
            self.memory_system = AdaptiveMemorySystem(self.data_loader, self.gemini_client)
            logger.info("Memory system initialized")
            
            # Initialize communication orchestrator
            self.orchestrator = CommunicationOrchestrator(
                self.data_loader,
                self.gemini_client,
                self.memory_system
            )
            
            await self.orchestrator.initialize()
            logger.info("Communication orchestrator initialized")
            
            self.initialized = True
            logger.info("Marketing Multi-Agent System initialization complete")
            
            return True
            
        except Exception as e:
            logger.error(f"System initialization failed: {e}")
            return False
    
    async def process_lead(self, lead_id: str, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """Process a single lead through the complete workflow"""
        if not self.initialized:
            raise RuntimeError("System not initialized")
        
        logger.info(f"Processing lead: {lead_id}")
        
        try:
            result = await self.orchestrator.process_lead_workflow(lead_id, context)
            
            logger.info(f"Lead {lead_id} processing completed with status: {result.get('status')}")
            
            return result
            
        except Exception as e:
            logger.error(f"Error processing lead {lead_id}: {e}")
            return {
                'lead_id': lead_id,
                'status': 'error',
                'error': str(e),
                'timestamp': datetime.now()
            }
    
    async def process_multiple_leads(self, lead_ids: List[str], batch_size: int = 5) -> List[Dict[str, Any]]:
        """Process multiple leads in batches"""
        if not self.initialized:
            raise RuntimeError("System not initialized")
        
        logger.info(f"Processing {len(lead_ids)} leads in batches of {batch_size}")
        
        results = []
        
        # Process in batches to avoid overwhelming the system
        for i in range(0, len(lead_ids), batch_size):
            batch = lead_ids[i:i + batch_size]
            
            logger.info(f"Processing batch {i//batch_size + 1}: {len(batch)} leads")
            
            # Process batch concurrently
            batch_tasks = [self.process_lead(lead_id) for lead_id in batch]
            batch_results = await asyncio.gather(*batch_tasks, return_exceptions=True)
            
            # Handle results and exceptions
            for lead_id, result in zip(batch, batch_results):
                if isinstance(result, Exception):
                    results.append({
                        'lead_id': lead_id,
                        'status': 'error',
                        'error': str(result),
                        'timestamp': datetime.now()
                    })
                else:
                    results.append(result)
            
            # Brief pause between batches
            if i + batch_size < len(lead_ids):
                await asyncio.sleep(1)
        
        logger.info(f"Completed processing {len(lead_ids)} leads")
        
        return results
    
    async def run_campaign_optimization(self, campaign_id: str = None) -> Dict[str, Any]:
        """Run campaign optimization analysis"""
        if not self.initialized:
            raise RuntimeError("System not initialized")
        
        logger.info("Running campaign optimization analysis")
        
        try:
            # Get optimization agent
            optimization_agent_ids = self.orchestrator.agent_registry.get(
                AgentType.CAMPAIGN_OPTIMIZATION, []
            )
            
            if not optimization_agent_ids:
                raise ValueError("No optimization agent available")
            
            optimization_agent = self.orchestrator.agents[optimization_agent_ids[0]]
            
            if campaign_id:
                # Optimize specific campaign
                result = await optimization_agent.process_lead(None, {'campaign_id': campaign_id})
            else:
                # Monitor all campaigns
                result = await optimization_agent.monitor_all_campaigns()
            
            logger.info("Campaign optimization analysis completed")
            
            return result
            
        except Exception as e:
            logger.error(f"Error in campaign optimization: {e}")
            return {
                'status': 'error',
                'error': str(e),
                'timestamp': datetime.now()
            }
    
    async def get_system_health(self) -> Dict[str, Any]:
        """Get comprehensive system health information"""
        if not self.initialized:
            return {'status': 'not_initialized'}
        
        try:
            # Get orchestrator status
            orchestrator_status = self.orchestrator.get_system_status()
            
            # Get individual agent statistics
            agent_statistics = {}
            
            for agent_type, agent_ids in self.orchestrator.agent_registry.items():
                for agent_id in agent_ids:
                    agent = self.orchestrator.agents[agent_id]
                    
                    if hasattr(agent, 'get_triage_statistics'):
                        agent_statistics[agent_id] = agent.get_triage_statistics()
                    elif hasattr(agent, 'get_engagement_statistics'):
                        agent_statistics[agent_id] = agent.get_engagement_statistics()
                    elif hasattr(agent, 'get_optimization_statistics'):
                        agent_statistics[agent_id] = agent.get_optimization_statistics()
                    else:
                        agent_statistics[agent_id] = agent.get_performance_metrics()
            
            return {
                'system_status': orchestrator_status,
                'agent_statistics': agent_statistics,
                'memory_system_status': self.memory_system.get_memory_stats(),
                'timestamp': datetime.now()
            }
            
        except Exception as e:
            logger.error(f"Error getting system health: {e}")
            return {
                'status': 'error',
                'error': str(e),
                'timestamp': datetime.now()
            }
    
    async def shutdown(self):
        """Gracefully shutdown the system"""
        logger.info("Shutting down Marketing Multi-Agent System")
        
        try:
            if self.orchestrator:
                await self.orchestrator.shutdown()
            
            logger.info("System shutdown complete")
            
        except Exception as e:
            logger.error(f"Error during system shutdown: {e}")

# System factory function
async def create_marketing_system() -> MarketingMultiAgentSystem:
    """Factory function to create and initialize the marketing system"""
    system = MarketingMultiAgentSystem()
    
    success = await system.initialize()
    
    if not success:
        raise RuntimeError("Failed to initialize Marketing Multi-Agent System")
    
    return system

# Main execution
async def main():
    """Main execution function"""
    system = None
    
    try:
        # Create and initialize system
        system = await create_marketing_system()
        
        logger.info("Marketing Multi-Agent System is ready")
        
        # Example usage - process some sample leads
        sample_leads = ['L0000001', 'L0000002', 'L0000003', 'L0000004', 'L0000005']
        
        logger.info("Processing sample leads...")
        results = await system.process_multiple_leads(sample_leads)
        
        # Display results
        for result in results:
            lead_id = result.get('lead_id')
            status = result.get('status')
            logger.info(f"Lead {lead_id}: {status}")
            
            if status == 'completed':
                stages = result.get('stages', [])
                for stage in stages:
                    stage_result = stage['result']
                    stage_name = stage['stage']
                    stage_success = stage_result.get('success', False)
                    logger.info(f"  {stage_name}: {'SUCCESS' if stage_success else 'FAILED'}")
        
        # Run campaign optimization
        logger.info("Running campaign optimization...")
        optimization_result = await system.run_campaign_optimization()
        
        if 'error' not in optimization_result:
            campaigns_analyzed = optimization_result.get('campaigns_analyzed', 0)
            optimizations_identified = optimization_result.get('optimizations_identified', 0)
            logger.info(f"Analyzed {campaigns_analyzed} campaigns, identified {optimizations_identified} optimization opportunities")
        
        # Display system health
        health_info = await system.get_system_health()
        logger.info(f"System health: {health_info['system_status']['orchestrator_state']}")
        
        logger.info("Demo completed successfully")
        
    except KeyboardInterrupt:
        logger.info("Received interrupt signal")
    except Exception as e:
        logger.error(f"Error in main execution: {e}")
    finally:
        if system:
            await system.shutdown()

if __name__ == "__main__":
    # Import required for agent type reference
    from agents.base_agent import AgentType
    
    # Run the main function
    asyncio.run(main())