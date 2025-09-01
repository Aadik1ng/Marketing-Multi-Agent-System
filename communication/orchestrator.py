import asyncio
import json
import logging
from typing import Dict, Any, List, Optional, Set
from datetime import datetime, timedelta
from collections import defaultdict, deque
from enum import Enum
import heapq

from agents.base_agent import BaseAgent, AgentMessage, AgentType, MessageType
from agents.lead_triage_agent import LeadTriageAgent
from agents.engagement_agent import EngagementAgent
from agents.campaign_optimization_agent import CampaignOptimizationAgent
from utils.data_loader import DataLoader
from utils.gemini_client import GeminiClient
from memory.memory_system import AdaptiveMemorySystem

logger = logging.getLogger(__name__)

class OrchestratorState(Enum):
    """Orchestrator operational states"""
    INITIALIZING = "initializing"
    RUNNING = "running"
    PAUSED = "paused"
    SHUTTING_DOWN = "shutting_down"
    ERROR = "error"

class MessagePriority(Enum):
    """Message priority levels for queue management"""
    CRITICAL = 1
    HIGH = 2
    MEDIUM = 5
    LOW = 8

class CommunicationOrchestrator:
    """
    Central communication orchestrator for multi-agent coordination
    
    Responsibilities:
    - Route messages between agents
    - Maintain conversation context and continuity
    - Handle escalations and handoffs
    - Monitor system health and performance
    - Implement load balancing and failover
    """
    
    def __init__(
        self,
        data_loader: DataLoader,
        gemini_client: GeminiClient,
        memory_system: AdaptiveMemorySystem
    ):
        self.data_loader = data_loader
        self.gemini_client = gemini_client
        self.memory_system = memory_system
        
        # System state
        self.state = OrchestratorState.INITIALIZING
        self.agents: Dict[str, BaseAgent] = {}
        self.agent_registry: Dict[AgentType, List[str]] = defaultdict(list)
        
        # Message management
        self.message_queue = []  # Priority queue for messages
        self.message_history: deque = deque(maxlen=10000)  # Recent message history
        self.pending_responses: Dict[str, Dict[str, Any]] = {}
        self.conversation_contexts: Dict[str, Dict[str, Any]] = {}
        
        # Performance monitoring
        self.metrics = {
            'messages_processed': 0,
            'successful_handoffs': 0,
            'failed_handoffs': 0,
            'escalations_handled': 0,
            'average_response_time': 0.0,
            'system_uptime': datetime.now()
        }
        
        # Configuration
        self.max_retries = 3
        self.message_timeout = 30  # seconds
        self.health_check_interval = 60  # seconds
        
        # Task management
        self.running_tasks: Set[asyncio.Task] = set()
        self.shutdown_event = asyncio.Event()
        
        self.logger = logging.getLogger(self.__class__.__name__)
        
    async def initialize(self):
        """Initialize the orchestrator and agents"""
        try:
            self.logger.info("Initializing Communication Orchestrator")
            
            # Initialize agents
            await self._initialize_agents()
            
            # Start background tasks
            await self._start_background_tasks()
            
            self.state = OrchestratorState.RUNNING
            self.logger.info("Communication Orchestrator initialized successfully")
            
        except Exception as e:
            self.state = OrchestratorState.ERROR
            self.logger.error(f"Error initializing orchestrator: {e}")
            raise
    
    async def _initialize_agents(self):
        """Initialize all marketing agents"""
        try:
            # Lead Triage Agent
            triage_agent = LeadTriageAgent(
                agent_id="triage-001",
                data_loader=self.data_loader,
                gemini_client=self.gemini_client,
                memory_system=self.memory_system
            )
            await self._register_agent(triage_agent)
            
            # Engagement Agent
            engagement_agent = EngagementAgent(
                agent_id="engagement-001",
                data_loader=self.data_loader,
                gemini_client=self.gemini_client,
                memory_system=self.memory_system
            )
            await self._register_agent(engagement_agent)
            
            # Campaign Optimization Agent
            optimization_agent = CampaignOptimizationAgent(
                agent_id="optimizer-001",
                data_loader=self.data_loader,
                gemini_client=self.gemini_client,
                memory_system=self.memory_system
            )
            await self._register_agent(optimization_agent)
            
            self.logger.info(f"Initialized {len(self.agents)} agents")
            
        except Exception as e:
            self.logger.error(f"Error initializing agents: {e}")
            raise
    
    async def _register_agent(self, agent: BaseAgent):
        """Register an agent with the orchestrator"""
        self.agents[agent.agent_id] = agent
        self.agent_registry[agent.agent_type].append(agent.agent_id)
        self.logger.info(f"Registered {agent.agent_type.value} agent: {agent.agent_id}")
    
    async def _start_background_tasks(self):
        """Start background tasks for orchestrator operation"""
        try:
            # Message processing task
            message_task = asyncio.create_task(self._message_processing_loop())
            self.running_tasks.add(message_task)
            
            # Health monitoring task
            health_task = asyncio.create_task(self._health_monitoring_loop())
            self.running_tasks.add(health_task)
            
            # Memory consolidation task
            memory_task = asyncio.create_task(self._memory_consolidation_loop())
            self.running_tasks.add(memory_task)
            
            self.logger.info("Background tasks started")
            
        except Exception as e:
            self.logger.error(f"Error starting background tasks: {e}")
            raise
    
    async def _message_processing_loop(self):
        """Main message processing loop"""
        while not self.shutdown_event.is_set():
            try:
                # Process queued messages
                await self._process_message_queue()
                
                # Collect new messages from agents
                await self._collect_agent_messages()
                
                # Handle timeouts
                await self._handle_message_timeouts()
                
                # Short sleep to prevent busy waiting
                await asyncio.sleep(0.1)
                
            except Exception as e:
                self.logger.error(f"Error in message processing loop: {e}")
                await asyncio.sleep(1)
    
    async def _process_message_queue(self):
        """Process messages in the priority queue"""
        messages_processed = 0
        max_messages_per_cycle = 10
        
        while self.message_queue and messages_processed < max_messages_per_cycle:
            try:
                # Get highest priority message
                _, message = heapq.heappop(self.message_queue)
                
                # Route and deliver message
                success = await self._route_message(message)
                
                if success:
                    self.metrics['messages_processed'] += 1
                    
                    # Record handoffs
                    if message.message_type == MessageType.HANDOFF:
                        self.metrics['successful_handoffs'] += 1
                    elif message.message_type == MessageType.ESCALATION:
                        self.metrics['escalations_handled'] += 1
                
                # Add to message history
                self.message_history.append({
                    'message_id': message.message_id,
                    'timestamp': message.timestamp,
                    'source': message.source_agent_type.value,
                    'destination': message.dest_agent_type.value,
                    'type': message.message_type.value,
                    'success': success
                })
                
                messages_processed += 1
                
            except Exception as e:
                self.logger.error(f"Error processing message: {e}")
    
    async def _collect_agent_messages(self):
        """Collect outgoing messages from all agents"""
        for agent_id, agent in self.agents.items():
            try:
                messages = agent.get_message_queue()
                
                for message in messages:
                    # Add to priority queue
                    priority = self._determine_message_priority(message)
                    heapq.heappush(self.message_queue, (priority, message))
                    
                    # Set up response tracking if needed
                    if message.message_type in [MessageType.REQUEST, MessageType.HANDOFF, MessageType.ESCALATION]:
                        self.pending_responses[message.message_id] = {
                            'message': message,
                            'timestamp': datetime.now(),
                            'retries': 0
                        }
                    
            except Exception as e:
                self.logger.error(f"Error collecting messages from {agent_id}: {e}")
    
    def _determine_message_priority(self, message: AgentMessage) -> int:
        """Determine message priority for queue ordering"""
        # Use message priority if set
        if hasattr(message, 'priority') and message.priority:
            return message.priority
        
        # Default priorities by message type
        priority_map = {
            MessageType.ESCALATION: MessagePriority.CRITICAL.value,
            MessageType.HANDOFF: MessagePriority.HIGH.value,
            MessageType.REQUEST: MessagePriority.MEDIUM.value,
            MessageType.RESPONSE: MessagePriority.MEDIUM.value,
            MessageType.NOTIFICATION: MessagePriority.LOW.value
        }
        
        return priority_map.get(message.message_type, MessagePriority.MEDIUM.value)
    
    async def _route_message(self, message: AgentMessage) -> bool:
        """Route message to appropriate destination agent"""
        try:
            start_time = datetime.now()
            
            # Find target agent
            target_agent = await self._find_target_agent(message)
            
            if not target_agent:
                self.logger.error(f"No target agent found for message {message.message_id}")
                return False
            
            # Update conversation context
            await self._update_conversation_context(message)
            
            # Deliver message
            response = await target_agent.receive_message(message)
            
            # Handle response if provided
            if response:
                # Add response to queue for delivery
                response_priority = self._determine_message_priority(response)
                heapq.heappush(self.message_queue, (response_priority, response))
            
            # Update metrics
            processing_time = (datetime.now() - start_time).total_seconds()
            self._update_response_time_metric(processing_time)
            
            # Clean up pending response tracking
            if message.message_id in self.pending_responses:
                del self.pending_responses[message.message_id]
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error routing message {message.message_id}: {e}")
            return False
    
    async def _find_target_agent(self, message: AgentMessage) -> Optional[BaseAgent]:
        """Find the appropriate target agent for a message"""
        
        # If specific agent ID is provided
        if message.dest_agent_id:
            return self.agents.get(message.dest_agent_id)
        
        # Find agent by type
        agent_ids = self.agent_registry.get(message.dest_agent_type, [])
        
        if not agent_ids:
            return None
        
        # Simple round-robin selection (could be enhanced with load balancing)
        # For now, just return the first available agent
        for agent_id in agent_ids:
            agent = self.agents.get(agent_id)
            if agent and agent.state.value not in ['error', 'maintenance']:
                return agent
        
        # If no healthy agents found, return any agent
        return self.agents.get(agent_ids[0]) if agent_ids else None
    
    async def _update_conversation_context(self, message: AgentMessage):
        """Update conversation context for continuity"""
        try:
            if message.conversation_id:
                context_key = message.conversation_id
                
                if context_key not in self.conversation_contexts:
                    self.conversation_contexts[context_key] = {
                        'conversation_id': message.conversation_id,
                        'lead_id': message.lead_id,
                        'created_at': datetime.now(),
                        'message_history': [],
                        'current_agent': None,
                        'handoff_history': []
                    }
                
                context = self.conversation_contexts[context_key]
                
                # Add message to history
                context['message_history'].append({
                    'message_id': message.message_id,
                    'timestamp': message.timestamp,
                    'source_agent': message.source_agent_type.value,
                    'dest_agent': message.dest_agent_type.value,
                    'message_type': message.message_type.value
                })
                
                # Track handoffs
                if message.message_type == MessageType.HANDOFF:
                    context['handoff_history'].append({
                        'from_agent': message.source_agent_type.value,
                        'to_agent': message.dest_agent_type.value,
                        'timestamp': message.timestamp,
                        'reasoning': message.context.get('handoff_reasoning', 'Not provided')
                    })
                    context['current_agent'] = message.dest_agent_type.value
                
                # Update last activity
                context['last_activity'] = datetime.now()
                
                # Keep only recent message history (last 50 messages)
                if len(context['message_history']) > 50:
                    context['message_history'] = context['message_history'][-50:]
        
        except Exception as e:
            self.logger.error(f"Error updating conversation context: {e}")
    
    async def _handle_message_timeouts(self):
        """Handle messages that have timed out waiting for responses"""
        current_time = datetime.now()
        timeout_duration = timedelta(seconds=self.message_timeout)
        
        timed_out_messages = []
        
        for message_id, pending_info in self.pending_responses.items():
            if current_time - pending_info['timestamp'] > timeout_duration:
                timed_out_messages.append(message_id)
        
        # Handle timed out messages
        for message_id in timed_out_messages:
            pending_info = self.pending_responses[message_id]
            message = pending_info['message']
            retries = pending_info['retries']
            
            if retries < self.max_retries:
                # Retry the message
                self.logger.warning(f"Retrying timed out message {message_id} (attempt {retries + 1})")
                
                priority = self._determine_message_priority(message)
                heapq.heappush(self.message_queue, (priority, message))
                
                # Update retry count
                self.pending_responses[message_id]['retries'] = retries + 1
                self.pending_responses[message_id]['timestamp'] = current_time
                
            else:
                # Max retries reached - escalate or fail
                self.logger.error(f"Message {message_id} failed after {self.max_retries} retries")
                
                await self._handle_failed_message(message)
                del self.pending_responses[message_id]
    
    async def _handle_failed_message(self, message: AgentMessage):
        """Handle messages that have permanently failed"""
        try:
            # Create escalation for failed message
            escalation_context = {
                'failed_message_id': message.message_id,
                'original_message_type': message.message_type.value,
                'failure_reason': 'message_timeout',
                'original_context': message.context
            }
            
            # If it was a critical message, create an escalation
            if message.message_type in [MessageType.ESCALATION, MessageType.HANDOFF]:
                escalation = AgentMessage(
                    source_agent_id="orchestrator",
                    source_agent_type=AgentType.MANAGER,
                    dest_agent_type=AgentType.MANAGER,
                    message_type=MessageType.ESCALATION,
                    lead_id=message.lead_id,
                    conversation_id=message.conversation_id,
                    context=escalation_context,
                    payload={'escalation_reason': 'communication_failure'},
                    priority=MessagePriority.CRITICAL.value,
                    escalation_reason='communication_failure'
                )
                
                # Add to queue for processing
                heapq.heappush(self.message_queue, (MessagePriority.CRITICAL.value, escalation))
                
                self.metrics['failed_handoffs'] += 1
        
        except Exception as e:
            self.logger.error(f"Error handling failed message: {e}")
    
    def _update_response_time_metric(self, processing_time: float):
        """Update average response time metric"""
        current_avg = self.metrics['average_response_time']
        total_processed = self.metrics['messages_processed']
        
        if total_processed > 1:
            # Rolling average
            self.metrics['average_response_time'] = (
                (current_avg * (total_processed - 1) + processing_time) / total_processed
            )
        else:
            self.metrics['average_response_time'] = processing_time
    
    async def _health_monitoring_loop(self):
        """Monitor system and agent health"""
        while not self.shutdown_event.is_set():
            try:
                await self._perform_health_checks()
                await asyncio.sleep(self.health_check_interval)
                
            except Exception as e:
                self.logger.error(f"Error in health monitoring: {e}")
                await asyncio.sleep(self.health_check_interval)
    
    async def _perform_health_checks(self):
        """Perform comprehensive system health checks"""
        try:
            health_report = {
                'timestamp': datetime.now(),
                'system_status': 'healthy',
                'agent_status': {},
                'queue_status': {
                    'pending_messages': len(self.message_queue),
                    'pending_responses': len(self.pending_responses),
                    'active_conversations': len(self.conversation_contexts)
                },
                'performance_metrics': self.metrics.copy()
            }
            
            # Check agent health
            unhealthy_agents = []
            for agent_id, agent in self.agents.items():
                try:
                    agent_metrics = agent.get_performance_metrics()
                    
                    health_report['agent_status'][agent_id] = {
                        'state': agent_metrics['current_state'],
                        'messages_processed': agent_metrics['messages_processed'],
                        'success_rate': (
                            agent_metrics['successful_operations'] / 
                            max(1, agent_metrics['successful_operations'] + agent_metrics['failed_operations'])
                        ),
                        'last_activity': agent_metrics.get('last_activity')
                    }
                    
                    # Mark unhealthy agents
                    if agent.state.value == 'error':
                        unhealthy_agents.append(agent_id)
                        
                except Exception as e:
                    self.logger.error(f"Error checking health of agent {agent_id}: {e}")
                    unhealthy_agents.append(agent_id)
            
            # Update system status
            if unhealthy_agents:
                health_report['system_status'] = 'degraded'
                health_report['unhealthy_agents'] = unhealthy_agents
            
            # Check for system overload
            if (len(self.message_queue) > 1000 or 
                len(self.pending_responses) > 100):
                health_report['system_status'] = 'overloaded'
            
            # Store health report in memory
            self.memory_system.short_term.store(
                f"health_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}", 
                health_report
            )
            
            # Log warnings for unhealthy state
            if health_report['system_status'] != 'healthy':
                self.logger.warning(f"System health status: {health_report['system_status']}")
            
        except Exception as e:
            self.logger.error(f"Error performing health checks: {e}")
    
    async def _memory_consolidation_loop(self):
        """Periodic memory consolidation"""
        consolidation_interval = 3600  # 1 hour
        
        while not self.shutdown_event.is_set():
            try:
                await asyncio.sleep(consolidation_interval)
                
                self.logger.info("Starting memory consolidation")
                
                consolidation_result = self.memory_system.consolidate_memories()
                
                if 'error' not in consolidation_result:
                    self.logger.info("Memory consolidation completed successfully")
                else:
                    self.logger.error(f"Memory consolidation failed: {consolidation_result['error']}")
                    
            except Exception as e:
                self.logger.error(f"Error in memory consolidation: {e}")
    
    async def process_lead_workflow(self, lead_id: str, initial_context: Dict[str, Any] = None) -> Dict[str, Any]:
        """Process a complete lead workflow through the agent system"""
        try:
            self.logger.info(f"Starting lead workflow for: {lead_id}")
            
            workflow_results = {
                'lead_id': lead_id,
                'workflow_id': f"workflow_{lead_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                'started_at': datetime.now(),
                'stages': [],
                'current_stage': 'triage',
                'status': 'in_progress'
            }
            
            # Stage 1: Lead Triage
            triage_result = await self._execute_triage_stage(lead_id, initial_context)
            workflow_results['stages'].append({
                'stage': 'triage',
                'result': triage_result,
                'completed_at': datetime.now()
            })
            
            if 'error' in triage_result or not triage_result.get('success', True):
                workflow_results['status'] = 'failed'
                workflow_results['failure_reason'] = 'triage_failed'
                return workflow_results
            
            # Stage 2: Engagement Strategy (if qualified)
            triage_category = triage_result.get('triage_category', 'Cold Lead')
            next_action = triage_result.get('next_action', {})
            
            # Run engagement for all leads except archived ones
            if (next_action.get('action_type') == 'handoff' or 
                triage_category in ['Campaign Qualified', 'General Inquiry']):
                workflow_results['current_stage'] = 'engagement'
                
                engagement_result = await self._execute_engagement_stage(
                    lead_id, triage_result
                )
                workflow_results['stages'].append({
                    'stage': 'engagement',
                    'result': engagement_result,
                    'completed_at': datetime.now()
                })
            
            # Stage 3: Campaign Optimization (if needed)
            if self._needs_optimization_review(workflow_results):
                workflow_results['current_stage'] = 'optimization'
                
                optimization_result = await self._execute_optimization_stage(
                    lead_id, workflow_results
                )
                workflow_results['stages'].append({
                    'stage': 'optimization',
                    'result': optimization_result,
                    'completed_at': datetime.now()
                })
            
            # Mark workflow as completed if we got this far
            workflow_results['status'] = 'completed'
            workflow_results['completed_at'] = datetime.now()
            
            # Store workflow results
            await self._store_workflow_results(workflow_results)
            
            self.logger.info(f"Lead workflow completed for {lead_id}: {len(workflow_results['stages'])} stages")
            
            return workflow_results
            
        except Exception as e:
            self.logger.error(f"Error in lead workflow: {e}")
            return {
                'lead_id': lead_id,
                'status': 'error',
                'error': str(e),
                'failed_at': datetime.now()
            }
    
    async def _execute_triage_stage(self, lead_id: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Execute lead triage stage"""
        try:
            # Find triage agent
            triage_agent_ids = self.agent_registry.get(AgentType.LEAD_TRIAGE, [])
            if not triage_agent_ids:
                raise ValueError("No triage agent available")
            
            triage_agent = self.agents[triage_agent_ids[0]]
            
            # Process lead
            result = await triage_agent.process_lead(lead_id, context or {})
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error in triage stage: {e}")
            return {'success': False, 'error': str(e)}
    
    async def _execute_engagement_stage(self, lead_id: str, triage_result: Dict[str, Any]) -> Dict[str, Any]:
        """Execute engagement stage"""
        try:
            # Find engagement agent
            engagement_agent_ids = self.agent_registry.get(AgentType.ENGAGEMENT, [])
            if not engagement_agent_ids:
                raise ValueError("No engagement agent available")
            
            engagement_agent = self.agents[engagement_agent_ids[0]]
            
            # Process engagement with triage context
            result = await engagement_agent.process_lead(lead_id, triage_result)
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error in engagement stage: {e}")
            return {'success': False, 'error': str(e)}
    
    async def _execute_optimization_stage(self, lead_id: str, workflow_context: Dict[str, Any]) -> Dict[str, Any]:
        """Execute optimization stage"""
        try:
            # Find optimization agent
            optimization_agent_ids = self.agent_registry.get(AgentType.CAMPAIGN_OPTIMIZATION, [])
            if not optimization_agent_ids:
                raise ValueError("No optimization agent available")
            
            optimization_agent = self.agents[optimization_agent_ids[0]]
            
            # Process optimization
            result = await optimization_agent.process_lead(lead_id, workflow_context)
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error in optimization stage: {e}")
            return {'success': False, 'error': str(e)}
    
    def _needs_optimization_review(self, workflow_results: Dict[str, Any]) -> bool:
        """Determine if workflow needs optimization review"""
        # Simple heuristic - could be more sophisticated
        stages = workflow_results.get('stages', [])
        
        for stage in stages:
            result = stage.get('result', {})
            
            # Check if there were performance issues
            if (result.get('lead_score', 0) < 50 or
                'escalation' in result.get('next_action', {}).get('action_type', '') or
                not result.get('success', False)):
                return True
        
        return False
    
    async def _store_workflow_results(self, workflow_results: Dict[str, Any]):
        """Store workflow results in memory system"""
        try:
            workflow_id = workflow_results['workflow_id']
            
            # Store in short-term memory
            self.memory_system.short_term.store(
                f"workflow_{workflow_id}",
                workflow_results
            )
            
            # If successful, store pattern in episodic memory
            if workflow_results.get('status') == 'completed':
                lead_id = workflow_results['lead_id']
                
                # Get lead context for pattern analysis
                lead_context = self.data_loader.get_lead_context(lead_id)
                industry = lead_context.get('lead_info', {}).get('industry', 'general')
                
                action_sequence = []
                for stage in workflow_results['stages']:
                    action_sequence.append({
                        'stage': stage['stage'],
                        'success': stage['result'].get('success', False),
                        'processing_time': (stage['completed_at'] - workflow_results['started_at']).total_seconds()
                    })
                
                # Calculate outcome score
                successful_stages = sum(1 for stage in workflow_results['stages'] 
                                      if stage['result'].get('success', False))
                total_stages = len(workflow_results['stages'])
                outcome_score = successful_stages / total_stages if total_stages > 0 else 0
                
                episode = {
                    'episode_id': f"workflow_{workflow_id}",
                    'scenario': f"lead_workflow_{industry}",
                    'action_sequence': action_sequence,
                    'outcome_score': outcome_score,
                    'notes': f"Complete lead workflow for {industry} industry lead"
                }
                
                self.memory_system.episodic.store(episode['episode_id'], episode)
        
        except Exception as e:
            self.logger.error(f"Error storing workflow results: {e}")
    
    async def shutdown(self):
        """Gracefully shutdown the orchestrator"""
        try:
            self.logger.info("Shutting down Communication Orchestrator")
            self.state = OrchestratorState.SHUTTING_DOWN
            
            # Signal shutdown to background tasks
            self.shutdown_event.set()
            
            # Wait for tasks to complete
            if self.running_tasks:
                await asyncio.gather(*self.running_tasks, return_exceptions=True)
            
            # Final memory consolidation
            try:
                self.memory_system.consolidate_memories()
            except Exception as e:
                self.logger.error(f"Error in final memory consolidation: {e}")
            
            self.logger.info("Communication Orchestrator shutdown complete")
            
        except Exception as e:
            self.logger.error(f"Error during shutdown: {e}")
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get comprehensive system status"""
        return {
            'orchestrator_state': self.state.value,
            'total_agents': len(self.agents),
            'agent_registry': {
                agent_type.value: len(agent_ids) 
                for agent_type, agent_ids in self.agent_registry.items()
            },
            'message_queue_size': len(self.message_queue),
            'pending_responses': len(self.pending_responses),
            'active_conversations': len(self.conversation_contexts),
            'performance_metrics': self.metrics,
            'memory_stats': self.memory_system.get_memory_stats(),
            'uptime_seconds': (datetime.now() - self.metrics['system_uptime']).total_seconds()
        }