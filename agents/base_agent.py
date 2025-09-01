from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Callable
import logging
import uuid
from datetime import datetime
from enum import Enum
from pydantic import BaseModel, Field
from utils.data_loader import DataLoader
from utils.gemini_client import GeminiClient
from memory.memory_system import AdaptiveMemorySystem

logger = logging.getLogger(__name__)

class AgentType(Enum):
    """Enumeration of agent types"""
    LEAD_TRIAGE = "LeadTriage"
    ENGAGEMENT = "Engagement"
    CAMPAIGN_OPTIMIZATION = "Optimizer"
    MANAGER = "Manager"

class MessageType(Enum):
    """Types of inter-agent messages"""
    HANDOFF = "handoff"
    ESCALATION = "escalation"
    REQUEST = "request"
    RESPONSE = "response"
    NOTIFICATION = "notification"

class AgentMessage(BaseModel):
    """Structured message for inter-agent communication"""
    message_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=datetime.now)
    source_agent_id: str
    source_agent_type: AgentType
    dest_agent_type: AgentType
    dest_agent_id: Optional[str] = None
    message_type: MessageType
    lead_id: Optional[str] = None
    conversation_id: Optional[str] = None
    context: Dict[str, Any] = Field(default_factory=dict)
    payload: Dict[str, Any] = Field(default_factory=dict)
    confidence_score: Optional[float] = None
    priority: int = Field(default=5, ge=1, le=10)  # 1 = highest priority
    escalation_reason: Optional[str] = None

class AgentState(Enum):
    """Agent operational states"""
    IDLE = "idle"
    PROCESSING = "processing"
    WAITING_RESPONSE = "waiting_response"
    ERROR = "error"
    MAINTENANCE = "maintenance"

class BaseAgent(ABC):
    """Abstract base class for all marketing agents"""
    
    def __init__(
        self, 
        agent_id: str,
        agent_type: AgentType,
        data_loader: DataLoader,
        gemini_client: GeminiClient,
        memory_system: AdaptiveMemorySystem
    ):
        self.agent_id = agent_id
        self.agent_type = agent_type
        self.data_loader = data_loader
        self.gemini_client = gemini_client
        self.memory_system = memory_system
        
        # Agent state
        self.state = AgentState.IDLE
        self.current_tasks = {}
        self.message_handlers = {}
        self.performance_metrics = {
            'messages_processed': 0,
            'successful_operations': 0,
            'failed_operations': 0,
            'average_processing_time': 0.0,
            'last_activity': None
        }
        
        # Communication
        self.message_queue = []
        self.response_callbacks = {}
        
        # Setup logging
        self.logger = logging.getLogger(f"{self.__class__.__name__}_{agent_id}")
        
        # Register default message handlers
        self._register_default_handlers()
        
        self.logger.info(f"Initialized {self.agent_type.value} agent {agent_id}")
    
    def _register_default_handlers(self):
        """Register default message handlers"""
        self.register_message_handler(MessageType.REQUEST, self._handle_request)
        self.register_message_handler(MessageType.RESPONSE, self._handle_response)
        self.register_message_handler(MessageType.NOTIFICATION, self._handle_notification)
    
    def register_message_handler(self, message_type: MessageType, handler: Callable):
        """Register a handler for specific message types"""
        self.message_handlers[message_type] = handler
    
    @abstractmethod
    async def process_lead(self, lead_id: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Process a lead - must be implemented by concrete agents"""
        pass
    
    @abstractmethod
    async def handle_escalation(self, escalation_context: Dict[str, Any]) -> Dict[str, Any]:
        """Handle escalation - must be implemented by concrete agents"""
        pass
    
    async def receive_message(self, message: AgentMessage) -> Optional[AgentMessage]:
        """Receive and process an inter-agent message"""
        try:
            self.logger.info(f"Received {message.message_type.value} message from {message.source_agent_type.value}")
            
            # Update performance metrics
            self.performance_metrics['messages_processed'] += 1
            self.performance_metrics['last_activity'] = datetime.now()
            
            # Handle the message based on type
            handler = self.message_handlers.get(message.message_type)
            if handler:
                response = await handler(message)
                
                if response:
                    self.performance_metrics['successful_operations'] += 1
                    return response
                else:
                    self.performance_metrics['failed_operations'] += 1
                    return None
            else:
                self.logger.warning(f"No handler for message type: {message.message_type}")
                self.performance_metrics['failed_operations'] += 1
                return None
                
        except Exception as e:
            self.logger.error(f"Error processing message: {e}")
            self.performance_metrics['failed_operations'] += 1
            return None
    
    async def _handle_request(self, message: AgentMessage) -> Optional[AgentMessage]:
        """Handle request messages"""
        try:
            # Process based on the request payload
            request_type = message.payload.get('request_type')
            
            if request_type == 'process_lead':
                lead_id = message.lead_id
                if not lead_id:
                    raise ValueError("Lead ID required for process_lead request")
                
                # Process the lead
                result = await self.process_lead(lead_id, message.context)
                
                # Create response message
                response = AgentMessage(
                    source_agent_id=self.agent_id,
                    source_agent_type=self.agent_type,
                    dest_agent_type=message.source_agent_type,
                    dest_agent_id=message.source_agent_id,
                    message_type=MessageType.RESPONSE,
                    lead_id=lead_id,
                    conversation_id=message.conversation_id,
                    context=message.context,
                    payload={'response_to': message.message_id, 'result': result}
                )
                
                return response
                
            elif request_type == 'escalation':
                result = await self.handle_escalation(message.context)
                
                response = AgentMessage(
                    source_agent_id=self.agent_id,
                    source_agent_type=self.agent_type,
                    dest_agent_type=message.source_agent_type,
                    dest_agent_id=message.source_agent_id,
                    message_type=MessageType.RESPONSE,
                    lead_id=message.lead_id,
                    conversation_id=message.conversation_id,
                    context=message.context,
                    payload={'response_to': message.message_id, 'result': result}
                )
                
                return response
                
        except Exception as e:
            self.logger.error(f"Error handling request: {e}")
            return None
    
    async def _handle_response(self, message: AgentMessage) -> Optional[AgentMessage]:
        """Handle response messages"""
        try:
            response_to = message.payload.get('response_to')
            if response_to in self.response_callbacks:
                callback = self.response_callbacks.pop(response_to)
                await callback(message)
                
            return None  # No response needed for responses
            
        except Exception as e:
            self.logger.error(f"Error handling response: {e}")
            return None
    
    async def _handle_notification(self, message: AgentMessage) -> Optional[AgentMessage]:
        """Handle notification messages"""
        try:
            notification_type = message.payload.get('notification_type')
            self.logger.info(f"Received notification: {notification_type}")
            
            # Store relevant notifications in memory
            if message.lead_id:
                memory_key = f"notification_{message.lead_id}_{notification_type}"
                self.memory_system.short_term.store(memory_key, {
                    'notification_type': notification_type,
                    'source_agent': message.source_agent_type.value,
                    'payload': message.payload,
                    'timestamp': message.timestamp
                })
            
            return None  # No response needed for notifications
            
        except Exception as e:
            self.logger.error(f"Error handling notification: {e}")
            return None
    
    async def send_message(
        self, 
        dest_agent_type: AgentType,
        message_type: MessageType,
        payload: Dict[str, Any],
        dest_agent_id: Optional[str] = None,
        lead_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        context: Dict[str, Any] = None,
        priority: int = 5,
        escalation_reason: Optional[str] = None,
        callback: Optional[Callable] = None
    ) -> str:
        """Send a message to another agent"""
        
        message = AgentMessage(
            source_agent_id=self.agent_id,
            source_agent_type=self.agent_type,
            dest_agent_type=dest_agent_type,
            dest_agent_id=dest_agent_id,
            message_type=message_type,
            lead_id=lead_id,
            conversation_id=conversation_id,
            context=context or {},
            payload=payload,
            priority=priority,
            escalation_reason=escalation_reason
        )
        
        # Store callback if provided
        if callback:
            self.response_callbacks[message.message_id] = callback
        
        # Add to message queue for processing by communication orchestrator
        self.message_queue.append(message)
        
        self.logger.info(f"Queued {message_type.value} message to {dest_agent_type.value}")
        
        return message.message_id
    
    async def handoff_lead(
        self, 
        lead_id: str,
        dest_agent_type: AgentType,
        context: Dict[str, Any],
        confidence_score: float,
        reasoning: str,
        conversation_id: Optional[str] = None
    ) -> str:
        """Hand off a lead to another agent"""
        
        # Prepare handoff context with comprehensive information
        handoff_context = {
            **context,
            'handoff_reasoning': reasoning,
            'source_agent_assessment': await self._create_handoff_assessment(lead_id, context),
            'recommended_actions': await self._get_recommended_actions(lead_id, context)
        }
        
        # Record the handoff action
        await self._record_agent_action(
            action_type='handoff',
            lead_id=lead_id,
            conversation_id=conversation_id,
            dest_agent_type=dest_agent_type,
            context=handoff_context
        )
        
        # Send handoff message
        message_id = await self.send_message(
            dest_agent_type=dest_agent_type,
            message_type=MessageType.HANDOFF,
            payload={
                'request_type': 'process_lead',
                'handoff_reasoning': reasoning,
                'confidence_score': confidence_score
            },
            lead_id=lead_id,
            conversation_id=conversation_id,
            context=handoff_context,
            priority=3  # High priority for handoffs
        )
        
        self.logger.info(f"Handed off lead {lead_id} to {dest_agent_type.value} with confidence {confidence_score}")
        
        return message_id
    
    async def escalate_lead(
        self,
        lead_id: str,
        escalation_reason: str,
        context: Dict[str, Any],
        conversation_id: Optional[str] = None,
        dest_agent_type: AgentType = AgentType.MANAGER
    ) -> str:
        """Escalate a lead to a higher authority"""
        
        # Prepare escalation context
        escalation_context = {
            **context,
            'escalation_reason': escalation_reason,
            'escalation_timestamp': datetime.now(),
            'escalating_agent': self.agent_type.value,
            'lead_history': await self._get_lead_history(lead_id)
        }
        
        # Record the escalation action
        await self._record_agent_action(
            action_type='escalate',
            lead_id=lead_id,
            conversation_id=conversation_id,
            dest_agent_type=dest_agent_type,
            context=escalation_context,
            escalation_reason=escalation_reason
        )
        
        # Send escalation message
        message_id = await self.send_message(
            dest_agent_type=dest_agent_type,
            message_type=MessageType.ESCALATION,
            payload={
                'request_type': 'escalation',
                'escalation_reason': escalation_reason
            },
            lead_id=lead_id,
            conversation_id=conversation_id,
            context=escalation_context,
            priority=1,  # Highest priority
            escalation_reason=escalation_reason
        )
        
        self.logger.warning(f"Escalated lead {lead_id} to {dest_agent_type.value}: {escalation_reason}")
        
        return message_id
    
    async def _create_handoff_assessment(self, lead_id: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """Create assessment for handoff context"""
        try:
            # Get comprehensive lead context
            lead_context = self.memory_system.get_comprehensive_context(lead_id)
            
            assessment = {
                'agent_type': self.agent_type.value,
                'assessment_timestamp': datetime.now(),
                'lead_score': context.get('lead_score'),
                'confidence': context.get('confidence'),
                'key_insights': context.get('key_insights', []),
                'completed_actions': context.get('completed_actions', []),
                'memory_summary': {
                    'long_term_profile': lead_context.get('long_term_profile', {}),
                    'interaction_count': len(lead_context.get('interactions', [])),
                    'last_interaction': context.get('last_interaction')
                }
            }
            
            return assessment
            
        except Exception as e:
            self.logger.error(f"Error creating handoff assessment: {e}")
            return {'error': str(e)}
    
    async def _get_recommended_actions(self, lead_id: str, context: Dict[str, Any]) -> List[str]:
        """Get recommended next actions for the lead"""
        try:
            # This would be implemented by specific agents
            return context.get('next_actions', [])
        except Exception as e:
            self.logger.error(f"Error getting recommended actions: {e}")
            return []
    
    async def _get_lead_history(self, lead_id: str) -> Dict[str, Any]:
        """Get comprehensive lead history"""
        try:
            return self.data_loader.get_lead_context(lead_id)
        except Exception as e:
            self.logger.error(f"Error getting lead history: {e}")
            return {}
    
    async def _record_agent_action(
        self,
        action_type: str,
        lead_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        dest_agent_type: Optional[AgentType] = None,
        context: Dict[str, Any] = None,
        escalation_reason: Optional[str] = None
    ):
        """Record agent action for audit and learning"""
        try:
            action_record = {
                'action_id': str(uuid.uuid4()),
                'timestamp': datetime.now(),
                'conversation_id': conversation_id,
                'lead_id': lead_id,
                'action_type': action_type,
                'source_agent': self.agent_id,
                'source_agent_type': self.agent_type.value,
                'dest_agent_type': dest_agent_type.value if dest_agent_type else None,
                'handoff_context_json': context or {},
                'escalation_reason': escalation_reason
            }
            
            # Store in memory for learning
            memory_key = f"action_{action_record['action_id']}"
            self.memory_system.short_term.store(memory_key, action_record)
            
            self.logger.info(f"Recorded {action_type} action for lead {lead_id}")
            
        except Exception as e:
            self.logger.error(f"Error recording agent action: {e}")
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """Get current performance metrics"""
        return {
            **self.performance_metrics,
            'agent_id': self.agent_id,
            'agent_type': self.agent_type.value,
            'current_state': self.state.value,
            'message_queue_size': len(self.message_queue),
            'active_callbacks': len(self.response_callbacks)
        }
    
    def get_message_queue(self) -> List[AgentMessage]:
        """Get current message queue and clear it"""
        messages = self.message_queue.copy()
        self.message_queue.clear()
        return messages
    
    async def update_state(self, new_state: AgentState):
        """Update agent state"""
        old_state = self.state
        self.state = new_state
        self.logger.info(f"State changed from {old_state.value} to {new_state.value}")
        
        # Record state change in memory
        state_change = {
            'timestamp': datetime.now(),
            'from_state': old_state.value,
            'to_state': new_state.value,
            'agent_id': self.agent_id,
            'agent_type': self.agent_type.value
        }
        
        memory_key = f"state_change_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.memory_system.short_term.store(memory_key, state_change)