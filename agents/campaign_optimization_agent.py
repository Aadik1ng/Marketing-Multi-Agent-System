from typing import Dict, Any, List, Optional, Tuple
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import logging
from enum import Enum
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

from agents.base_agent import BaseAgent, AgentType, AgentState, MessageType
from utils.data_loader import DataLoader
from utils.gemini_client import GeminiClient
from memory.memory_system import AdaptiveMemorySystem
from config import Config

logger = logging.getLogger(__name__)

class OptimizationPriority(Enum):
    """Optimization priority levels"""
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"

class CampaignOptimizationAgent(BaseAgent):
    """
    Campaign Optimization Agent: Performance monitoring and strategic optimization
    
    Core Responsibilities:
    - Monitor campaign performance metrics against benchmarks
    - Identify underperforming campaigns using statistical analysis
    - Generate optimization recommendations
    - Implement escalation protocols for complex scenarios
    - Learn from successful optimization patterns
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
            agent_type=AgentType.CAMPAIGN_OPTIMIZATION,
            data_loader=data_loader,
            gemini_client=gemini_client,
            memory_system=memory_system
        )
        
        # Optimization-specific configuration
        self.performance_thresholds = {
            'ctr_min': 0.02,  # 2% minimum CTR
            'conversion_rate_min': Config.CONVERSION_THRESHOLD,
            'roas_min': 2.0,  # 2:1 minimum ROAS
            'cpl_max': 50.0,  # Maximum cost per lead
            'engagement_rate_min': Config.ENGAGEMENT_THRESHOLD
        }
        
        # Statistical models for optimization
        self.performance_predictors = {}
        self.anomaly_detection_models = {}
        
        # Historical benchmarks
        self.industry_benchmarks = {}
        self.campaign_baselines = {}
        
        # Initialize optimization data
        self._initialize_optimization_data()
        
        self.logger.info("Campaign Optimization Agent initialized successfully")
    
    def _initialize_optimization_data(self):
        """Initialize optimization-specific data and models"""
        try:
            # Load and analyze historical campaign data
            campaign_daily_df = self.data_loader.get_campaign_daily_data()
            campaigns_df = self.data_loader.get_campaigns_data()
            conversions_df = self.data_loader.get_conversions_data()
            
            # Calculate industry benchmarks
            self._calculate_industry_benchmarks(campaign_daily_df, campaigns_df)
            
            # Build performance prediction models
            self._build_performance_models(campaign_daily_df, campaigns_df, conversions_df)
            
            # Analyze successful optimization patterns
            self._analyze_optimization_patterns()
            
            self.logger.info("Campaign optimization data initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Error initializing optimization data: {e}")
    
    def _calculate_industry_benchmarks(self, daily_df: pd.DataFrame, campaigns_df: pd.DataFrame):
        """Calculate industry and channel benchmarks from historical data"""
        try:
            # Merge daily data with campaign info
            merged_df = daily_df.merge(campaigns_df, on='campaign_id', how='left')
            
            # Calculate benchmarks by industry
            for industry in merged_df['primary_region'].unique():
                if pd.isna(industry):
                    continue
                    
                industry_data = merged_df[merged_df['primary_region'] == industry]
                
                if len(industry_data) > 0:
                    self.industry_benchmarks[industry] = {
                        'ctr': industry_data['ctr'].median(),
                        'conversion_rate': (industry_data['conversions'] / industry_data['clicks']).median(),
                        'roas': industry_data['roas'].median(),
                        'cpl_usd': industry_data['cpl_usd'].median()
                    }
            
            # Global benchmarks as fallback
            self.industry_benchmarks['global'] = {
                'ctr': daily_df['ctr'].median(),
                'conversion_rate': (daily_df['conversions'] / daily_df['clicks'].replace(0, 1)).median(),
                'roas': daily_df['roas'].median(),
                'cpl_usd': daily_df['cpl_usd'].median()
            }
            
            self.logger.info(f"Calculated benchmarks for {len(self.industry_benchmarks)} segments")
            
        except Exception as e:
            self.logger.error(f"Error calculating benchmarks: {e}")
    
    def _build_performance_models(self, daily_df: pd.DataFrame, campaigns_df: pd.DataFrame, conversions_df: pd.DataFrame):
        """Build predictive models for performance optimization"""
        try:
            # Merge data for model training
            merged_df = daily_df.merge(campaigns_df, on='campaign_id', how='left')
            
            # Prepare features for prediction
            feature_columns = ['impressions', 'clicks', 'cost_usd', 'daily_budget_usd']
            target_columns = ['ctr', 'roas', 'conversions']
            
            # Build models for each target metric
            for target in target_columns:
                if target in merged_df.columns:
                    # Prepare data
                    feature_data = merged_df[feature_columns].fillna(0)
                    target_data = merged_df[target].fillna(0)
                    
                    # Filter out zero/invalid values
                    valid_mask = (target_data > 0) & (feature_data.sum(axis=1) > 0)
                    
                    if valid_mask.sum() > 10:  # Need minimum samples
                        X = feature_data[valid_mask]
                        y = target_data[valid_mask]
                        
                        # Scale features
                        scaler = StandardScaler()
                        X_scaled = scaler.fit_transform(X)
                        
                        # Train model
                        model = LinearRegression()
                        model.fit(X_scaled, y)
                        
                        # Store model and scaler
                        self.performance_predictors[target] = {
                            'model': model,
                            'scaler': scaler,
                            'features': feature_columns,
                            'score': model.score(X_scaled, y)
                        }
                        
                        self.logger.info(f"Built {target} prediction model with R² = {model.score(X_scaled, y):.3f}")
            
        except Exception as e:
            self.logger.error(f"Error building performance models: {e}")
    
    def _analyze_optimization_patterns(self):
        """Analyze historical optimization patterns from episodic memory"""
        try:
            # Get successful optimization episodes
            optimization_episodes = self.memory_system.episodic.get_best_practices("campaign_optimization")
            
            # Analyze patterns in successful optimizations
            if optimization_episodes:
                patterns = {}
                for episode in optimization_episodes:
                    action_sequence = episode.get('action_sequence', [])
                    for action in action_sequence:
                        action_type = action.get('action', 'unknown')
                        if action_type not in patterns:
                            patterns[action_type] = []
                        patterns[action_type].append(action)
                
                self.optimization_patterns = patterns
                self.logger.info(f"Analyzed {len(optimization_episodes)} successful optimization patterns")
            
        except Exception as e:
            self.logger.error(f"Error analyzing optimization patterns: {e}")
    
    async def process_lead(self, lead_id: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process lead-specific optimization (usually triggered by performance issues)
        """
        try:
            await self.update_state(AgentState.PROCESSING)
            
            self.logger.info(f"Processing optimization request for lead: {lead_id}")
            
            # Get lead and campaign context
            lead_context = self.data_loader.get_lead_context(lead_id)
            
            if not lead_context.get('lead_info'):
                raise ValueError(f"Lead {lead_id} not found")
            
            campaign_id = lead_context['lead_info'].get('campaign_id')
            if not campaign_id:
                raise ValueError(f"No campaign associated with lead {lead_id}")
            
            # Analyze campaign performance
            campaign_analysis = await self._analyze_campaign_performance(campaign_id)
            
            # Generate optimization recommendations
            optimizations = await self._generate_campaign_optimizations(
                campaign_id, campaign_analysis, context
            )
            
            # Execute high-priority optimizations
            execution_results = await self._execute_optimizations(campaign_id, optimizations)
            
            # Update memory with optimization results
            await self._update_optimization_memory(campaign_id, optimizations, execution_results)
            
            await self.update_state(AgentState.IDLE)
            
            result = {
                'lead_id': lead_id,
                'campaign_id': campaign_id,
                'performance_analysis': campaign_analysis,
                'optimizations': optimizations,
                'execution_results': execution_results,
                'processed_by': self.agent_id,
                'processed_at': datetime.now(),
                'success': True
            }
            
            self.logger.info(f"Optimization completed for campaign {campaign_id}")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error processing optimization: {e}")
            await self.update_state(AgentState.ERROR)
            
            return {
                'error': str(e),
                'lead_id': lead_id,
                'processed_by': self.agent_id,
                'processed_at': datetime.now(),
                'success': False
            }
    
    async def _analyze_campaign_performance(self, campaign_id: str) -> Dict[str, Any]:
        """Analyze comprehensive campaign performance"""
        try:
            # Get campaign context
            campaign_context = self.data_loader.get_campaign_context(campaign_id)
            
            if not campaign_context.get('campaign_info'):
                raise ValueError(f"Campaign {campaign_id} not found")
            
            campaign_info = campaign_context['campaign_info']
            daily_performance = campaign_context.get('daily_performance', [])
            
            if not daily_performance:
                return {'error': 'No performance data available', 'campaign_id': campaign_id}
            
            # Convert to DataFrame for analysis
            daily_df = pd.DataFrame(daily_performance)
            daily_df['date'] = pd.to_datetime(daily_df['date'])
            
            # Calculate overall metrics
            total_metrics = {
                'total_impressions': daily_df['impressions'].sum(),
                'total_clicks': daily_df['clicks'].sum(),
                'total_conversions': daily_df['conversions'].sum(),
                'total_cost': daily_df['cost_usd'].sum(),
                'total_revenue': daily_df['revenue_usd'].sum(),
                'avg_ctr': daily_df['ctr'].mean(),
                'avg_cpl': daily_df['cpl_usd'].mean(),
                'avg_roas': daily_df['roas'].mean(),
                'campaign_duration_days': len(daily_df)
            }
            
            # Trend analysis
            trends = await self._analyze_performance_trends(daily_df)
            
            # Benchmark comparison
            benchmarks = await self._compare_to_benchmarks(total_metrics, campaign_info)
            
            # Anomaly detection
            anomalies = await self._detect_performance_anomalies(daily_df)
            
            # Performance scoring
            performance_score = await self._calculate_performance_score(total_metrics, benchmarks)
            
            analysis = {
                'campaign_id': campaign_id,
                'analysis_date': datetime.now(),
                'overall_metrics': total_metrics,
                'performance_trends': trends,
                'benchmark_comparison': benchmarks,
                'detected_anomalies': anomalies,
                'performance_score': performance_score,
                'data_quality': {
                    'days_analyzed': len(daily_df),
                    'data_completeness': self._assess_data_completeness(daily_df)
                }
            }
            
            return analysis
            
        except Exception as e:
            self.logger.error(f"Error analyzing campaign performance: {e}")
            return {'error': str(e), 'campaign_id': campaign_id}
    
    async def _analyze_performance_trends(self, daily_df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze performance trends over time"""
        try:
            trends = {}
            
            # Key metrics to analyze
            metrics = ['ctr', 'cpl_usd', 'roas', 'conversions']
            
            for metric in metrics:
                if metric in daily_df.columns and len(daily_df) > 3:
                    values = daily_df[metric].dropna()
                    if len(values) > 1:
                        # Calculate trend direction
                        x = np.arange(len(values))
                        slope = np.polyfit(x, values, 1)[0]
                        
                        # Recent vs historical performance
                        recent_avg = values.tail(7).mean() if len(values) >= 7 else values.mean()
                        historical_avg = values.head(len(values)//2).mean() if len(values) > 7 else values.mean()
                        
                        percent_change = ((recent_avg - historical_avg) / historical_avg * 100) if historical_avg > 0 else 0
                        
                        trends[metric] = {
                            'direction': 'improving' if slope > 0 else 'declining' if slope < 0 else 'stable',
                            'slope': float(slope),
                            'recent_avg': float(recent_avg),
                            'historical_avg': float(historical_avg),
                            'percent_change': round(percent_change, 2),
                            'volatility': float(values.std())
                        }
            
            return trends
            
        except Exception as e:
            self.logger.error(f"Error analyzing trends: {e}")
            return {}
    
    async def _compare_to_benchmarks(self, metrics: Dict[str, Any], campaign_info: Dict[str, Any]) -> Dict[str, Any]:
        """Compare campaign metrics to industry benchmarks"""
        try:
            # Determine appropriate benchmark
            region = campaign_info.get('primary_region', 'global')
            benchmark = self.industry_benchmarks.get(region, self.industry_benchmarks.get('global', {}))
            
            comparisons = {}
            
            # Compare key metrics
            metric_mappings = {
                'avg_ctr': 'ctr',
                'avg_cpl': 'cpl_usd',
                'avg_roas': 'roas'
            }
            
            for campaign_metric, benchmark_key in metric_mappings.items():
                if campaign_metric in metrics and benchmark_key in benchmark:
                    campaign_value = metrics[campaign_metric]
                    benchmark_value = benchmark[benchmark_key]
                    
                    if campaign_value > 0 and benchmark_value > 0:
                        ratio = campaign_value / benchmark_value
                        
                        if benchmark_key == 'cpl_usd':  # Lower is better for CPL
                            status = 'above' if ratio < 1 else 'below' if ratio > 1.2 else 'at'
                        else:  # Higher is better for CTR, ROAS
                            status = 'above' if ratio > 1.1 else 'below' if ratio < 0.9 else 'at'
                        
                        comparisons[campaign_metric] = {
                            'current': round(campaign_value, 4),
                            'benchmark': round(benchmark_value, 4),
                            'ratio': round(ratio, 2),
                            'status': status,
                            'performance_gap': round((campaign_value - benchmark_value) / benchmark_value * 100, 1)
                        }
            
            # Overall benchmark score
            benchmark_scores = []
            for metric_data in comparisons.values():
                if metric_data['status'] == 'above':
                    benchmark_scores.append(1.0)
                elif metric_data['status'] == 'at':
                    benchmark_scores.append(0.8)
                else:
                    benchmark_scores.append(0.4)
            
            overall_benchmark_score = np.mean(benchmark_scores) if benchmark_scores else 0.5
            
            return {
                'comparisons': comparisons,
                'overall_benchmark_score': round(overall_benchmark_score, 2),
                'benchmark_source': region
            }
            
        except Exception as e:
            self.logger.error(f"Error comparing to benchmarks: {e}")
            return {}
    
    async def _detect_performance_anomalies(self, daily_df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Detect performance anomalies using statistical methods"""
        try:
            anomalies = []
            
            metrics_to_check = ['ctr', 'cpl_usd', 'roas', 'conversions']
            
            for metric in metrics_to_check:
                if metric in daily_df.columns and len(daily_df) > 7:
                    values = daily_df[metric].dropna()
                    
                    if len(values) > 7:
                        # Calculate rolling statistics
                        rolling_mean = values.rolling(window=7).mean()
                        rolling_std = values.rolling(window=7).std()
                        
                        # Z-score based anomaly detection
                        z_scores = np.abs((values - rolling_mean) / rolling_std)
                        
                        # Find anomalies (Z-score > 2)
                        anomaly_mask = z_scores > 2
                        
                        if anomaly_mask.any():
                            anomaly_dates = daily_df.loc[anomaly_mask.index[anomaly_mask], 'date']
                            anomaly_values = values[anomaly_mask]
                            
                            for date, value in zip(anomaly_dates, anomaly_values):
                                anomalies.append({
                                    'metric': metric,
                                    'date': date.isoformat(),
                                    'value': float(value),
                                    'severity': 'high' if z_scores.loc[anomaly_mask].max() > 3 else 'medium',
                                    'type': 'statistical_outlier'
                                })
            
            # Detect sudden drops/spikes
            for metric in metrics_to_check:
                if metric in daily_df.columns and len(daily_df) > 3:
                    values = daily_df[metric].dropna()
                    pct_change = values.pct_change().abs()
                    
                    # Find sudden changes > 50%
                    sudden_changes = pct_change > 0.5
                    
                    if sudden_changes.any():
                        change_dates = daily_df.loc[sudden_changes.index[sudden_changes], 'date']
                        change_values = values[sudden_changes]
                        
                        for date, value in zip(change_dates, change_values):
                            anomalies.append({
                                'metric': metric,
                                'date': date.isoformat(),
                                'value': float(value),
                                'severity': 'medium',
                                'type': 'sudden_change'
                            })
            
            return anomalies
            
        except Exception as e:
            self.logger.error(f"Error detecting anomalies: {e}")
            return []
    
    async def _calculate_performance_score(self, metrics: Dict[str, Any], benchmarks: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate overall performance score"""
        try:
            # Base score components
            scores = []
            
            # Efficiency scores (cost-based)
            if metrics.get('total_cost', 0) > 0 and metrics.get('total_revenue', 0) > 0:
                roi = (metrics['total_revenue'] - metrics['total_cost']) / metrics['total_cost']
                roi_score = min(1.0, max(0.0, (roi + 0.5) / 1.5))  # Normalize ROI
                scores.append(('roi', roi_score, 0.3))
            
            # Engagement scores
            ctr_score = min(1.0, max(0.0, metrics.get('avg_ctr', 0) / 0.05))  # 5% CTR = 1.0
            scores.append(('ctr', ctr_score, 0.2))
            
            # Conversion efficiency
            if metrics.get('total_clicks', 0) > 0:
                conversion_rate = metrics.get('total_conversions', 0) / metrics['total_clicks']
                conv_score = min(1.0, max(0.0, conversion_rate / 0.1))  # 10% conversion = 1.0
                scores.append(('conversion', conv_score, 0.25))
            
            # Benchmark performance
            benchmark_score = benchmarks.get('overall_benchmark_score', 0.5)
            scores.append(('benchmark', benchmark_score, 0.25))
            
            # Calculate weighted average
            weighted_score = sum(score * weight for _, score, weight in scores) / sum(weight for _, _, weight in scores)
            
            # Grade assignment
            if weighted_score >= 0.8:
                grade = 'A'
                status = 'excellent'
            elif weighted_score >= 0.6:
                grade = 'B'
                status = 'good'
            elif weighted_score >= 0.4:
                grade = 'C'
                status = 'average'
            elif weighted_score >= 0.2:
                grade = 'D'
                status = 'below_average'
            else:
                grade = 'F'
                status = 'poor'
            
            return {
                'overall_score': round(weighted_score, 3),
                'grade': grade,
                'status': status,
                'component_scores': {name: round(score, 3) for name, score, _ in scores}
            }
            
        except Exception as e:
            self.logger.error(f"Error calculating performance score: {e}")
            return {'overall_score': 0.5, 'grade': 'C', 'status': 'unknown'}
    
    def _assess_data_completeness(self, daily_df: pd.DataFrame) -> float:
        """Assess completeness of campaign data"""
        try:
            required_columns = ['impressions', 'clicks', 'cost_usd', 'ctr']
            total_cells = len(daily_df) * len(required_columns)
            
            if total_cells == 0:
                return 0.0
            
            missing_cells = daily_df[required_columns].isnull().sum().sum()
            completeness = 1.0 - (missing_cells / total_cells)
            
            return round(completeness, 3)
            
        except Exception as e:
            self.logger.error(f"Error assessing data completeness: {e}")
            return 0.0
    
    async def _generate_campaign_optimizations(
        self, 
        campaign_id: str, 
        analysis: Dict[str, Any], 
        context: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate comprehensive optimization recommendations"""
        try:
            optimizations = {
                'budget_optimizations': [],
                'targeting_optimizations': [],
                'creative_optimizations': [],
                'bidding_optimizations': [],
                'timing_optimizations': [],
                'escalations': []
            }
            
            performance_score = analysis.get('performance_score', {})
            benchmarks = analysis.get('benchmark_comparison', {})
            trends = analysis.get('performance_trends', {})
            anomalies = analysis.get('detected_anomalies', [])
            
            # Budget optimizations
            if performance_score.get('overall_score', 0) < 0.4:
                optimizations['budget_optimizations'].append({
                    'action': 'reduce_budget',
                    'recommendation': 'Reduce daily budget by 30% due to poor performance',
                    'priority': OptimizationPriority.HIGH.value,
                    'expected_impact': 'Cost reduction without significant lead loss',
                    'implementation_effort': 'low'
                })
            elif performance_score.get('overall_score', 0) > 0.8:
                optimizations['budget_optimizations'].append({
                    'action': 'increase_budget',
                    'recommendation': 'Increase budget by 20% to capitalize on strong performance',
                    'priority': OptimizationPriority.MEDIUM.value,
                    'expected_impact': 'Increase lead volume at current efficiency',
                    'implementation_effort': 'low'
                })
            
            # Targeting optimizations based on benchmark comparison
            for metric, comparison in benchmarks.get('comparisons', {}).items():
                if comparison['status'] == 'below':
                    if metric == 'avg_ctr':
                        optimizations['targeting_optimizations'].append({
                            'action': 'refine_audience',
                            'recommendation': f"CTR {comparison['performance_gap']}% below benchmark - refine audience targeting",
                            'priority': OptimizationPriority.HIGH.value,
                            'expected_impact': 'Improved engagement and lower costs',
                            'implementation_effort': 'medium'
                        })
                    elif metric == 'avg_roas':
                        optimizations['targeting_optimizations'].append({
                            'action': 'exclude_poor_segments',
                            'recommendation': f"ROAS {comparison['performance_gap']}% below benchmark - exclude underperforming segments",
                            'priority': OptimizationPriority.HIGH.value,
                            'expected_impact': 'Higher conversion rates and better ROI',
                            'implementation_effort': 'medium'
                        })
            
            # Creative optimizations based on trends
            for metric, trend in trends.items():
                if trend['direction'] == 'declining' and abs(trend['percent_change']) > 20:
                    if metric == 'ctr':
                        optimizations['creative_optimizations'].append({
                            'action': 'refresh_creatives',
                            'recommendation': f"CTR declining by {trend['percent_change']}% - refresh ad creatives",
                            'priority': OptimizationPriority.HIGH.value,
                            'expected_impact': 'Restore engagement levels',
                            'implementation_effort': 'high'
                        })
            
            # Anomaly-based optimizations
            high_severity_anomalies = [a for a in anomalies if a['severity'] == 'high']
            if high_severity_anomalies:
                optimizations['escalations'].append({
                    'action': 'investigate_anomalies',
                    'recommendation': f"Investigate {len(high_severity_anomalies)} high-severity performance anomalies",
                    'priority': OptimizationPriority.CRITICAL.value,
                    'expected_impact': 'Prevent further performance degradation',
                    'implementation_effort': 'high',
                    'escalation_reason': 'performance_anomalies'
                })
            
            # Use AI for additional insights
            ai_optimizations = await self._get_ai_optimization_insights(campaign_id, analysis)
            if 'error' not in ai_optimizations:
                optimizations['ai_insights'] = ai_optimizations
            
            return optimizations
            
        except Exception as e:
            self.logger.error(f"Error generating optimizations: {e}")
            return {'error': str(e)}
    
    async def _get_ai_optimization_insights(self, campaign_id: str, analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Get AI-powered optimization insights using Gemini"""
        try:
            # Get campaign context
            campaign_context = self.data_loader.get_campaign_context(campaign_id)
            
            # Use Gemini for campaign optimization analysis
            ai_result = self.gemini_client.generate_campaign_optimization(
                campaign_context, 
                analysis
            )
            
            return ai_result
            
        except Exception as e:
            self.logger.error(f"Error getting AI insights: {e}")
            return {'error': str(e)}
    
    async def _execute_optimizations(
        self, 
        campaign_id: str, 
        optimizations: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Execute optimization recommendations"""
        try:
            execution_results = {
                'executed': [],
                'scheduled': [],
                'escalated': [],
                'failed': []
            }
            
            # Execute high-priority optimizations immediately
            for category, opts in optimizations.items():
                if category == 'escalations':
                    continue  # Handle escalations separately
                    
                for opt in opts:
                    priority = opt.get('priority', 'medium')
                    
                    if priority in ['critical', 'high']:
                        try:
                            # Simulate optimization execution
                            result = await self._simulate_optimization_execution(opt)
                            
                            execution_results['executed'].append({
                                'optimization': opt,
                                'result': result,
                                'executed_at': datetime.now()
                            })
                            
                        except Exception as e:
                            execution_results['failed'].append({
                                'optimization': opt,
                                'error': str(e)
                            })
                    else:
                        # Schedule medium/low priority optimizations
                        execution_results['scheduled'].append({
                            'optimization': opt,
                            'scheduled_for': datetime.now() + timedelta(hours=24)
                        })
            
            # Handle escalations
            escalations = optimizations.get('escalations', [])
            for escalation in escalations:
                try:
                    escalation_result = await self._handle_optimization_escalation(
                        campaign_id, escalation
                    )
                    
                    execution_results['escalated'].append({
                        'escalation': escalation,
                        'result': escalation_result,
                        'escalated_at': datetime.now()
                    })
                    
                except Exception as e:
                    execution_results['failed'].append({
                        'optimization': escalation,
                        'error': str(e)
                    })
            
            return execution_results
            
        except Exception as e:
            self.logger.error(f"Error executing optimizations: {e}")
            return {'error': str(e)}
    
    async def _simulate_optimization_execution(self, optimization: Dict[str, Any]) -> Dict[str, Any]:
        """Simulate execution of an optimization (in real system, this would make actual changes)"""
        
        action = optimization.get('action', 'unknown')
        
        # Simulate different types of optimizations
        if action == 'reduce_budget':
            return {
                'status': 'executed',
                'action_taken': 'Reduced daily budget by 30%',
                'estimated_savings': '$150/day'
            }
        elif action == 'increase_budget':
            return {
                'status': 'executed',
                'action_taken': 'Increased daily budget by 20%',
                'estimated_impact': '20% more impressions'
            }
        elif action == 'refine_audience':
            return {
                'status': 'executed',
                'action_taken': 'Refined audience targeting criteria',
                'estimated_impact': '15% improvement in CTR expected'
            }
        elif action == 'refresh_creatives':
            return {
                'status': 'scheduled',
                'action_taken': 'Creative refresh scheduled for review',
                'estimated_timeline': '3-5 business days'
            }
        else:
            return {
                'status': 'executed',
                'action_taken': f'Applied {action} optimization',
                'estimated_impact': 'Performance improvement expected'
            }
    
    async def _handle_optimization_escalation(
        self, 
        campaign_id: str, 
        escalation: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Handle optimization escalations"""
        
        escalation_reason = escalation.get('escalation_reason', 'performance_issues')
        
        # Send escalation message to manager
        escalation_context = {
            'campaign_id': campaign_id,
            'escalation_reason': escalation_reason,
            'optimization_details': escalation,
            'escalated_by': self.agent_id,
            'escalated_at': datetime.now()
        }
        
        message_id = await self.escalate_lead(
            lead_id=None,  # Campaign-level escalation
            escalation_reason=escalation_reason,
            context=escalation_context
        )
        
        return {
            'status': 'escalated',
            'message_id': message_id,
            'escalation_context': escalation_context
        }
    
    async def _update_optimization_memory(
        self, 
        campaign_id: str, 
        optimizations: Dict[str, Any], 
        execution_results: Dict[str, Any]
    ):
        """Update memory with optimization results for learning"""
        try:
            # Store optimization episode in episodic memory
            action_sequence = []
            
            for category, opts in optimizations.items():
                for opt in opts:
                    action_sequence.append({
                        'category': category,
                        'action': opt.get('action'),
                        'priority': opt.get('priority'),
                        'expected_impact': opt.get('expected_impact')
                    })
            
            # Calculate outcome score based on execution success
            total_optimizations = sum(len(opts) for opts in optimizations.values())
            successful_executions = len(execution_results.get('executed', []))
            
            outcome_score = successful_executions / total_optimizations if total_optimizations > 0 else 0.5
            
            episode_id = f"optimization_{campaign_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            episode = {
                'episode_id': episode_id,
                'scenario': f"campaign_optimization_{campaign_id}",
                'action_sequence': action_sequence,
                'outcome_score': outcome_score,
                'notes': f"Campaign optimization with {successful_executions}/{total_optimizations} successful executions"
            }
            
            self.memory_system.episodic.store(episode_id, episode)
            
            # Update short-term memory with recent optimization
            optimization_record = {
                'campaign_id': campaign_id,
                'optimizations_applied': len(execution_results.get('executed', [])),
                'optimizations_scheduled': len(execution_results.get('scheduled', [])),
                'escalations_created': len(execution_results.get('escalated', [])),
                'optimization_score': outcome_score,
                'agent_id': self.agent_id,
                'created_at': datetime.now()
            }
            
            memory_key = f"optimization_{campaign_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            self.memory_system.short_term.store(memory_key, optimization_record)
            
        except Exception as e:
            self.logger.error(f"Error updating optimization memory: {e}")
    
    async def handle_escalation(self, escalation_context: Dict[str, Any]) -> Dict[str, Any]:
        """Handle escalated optimization scenarios requiring human intervention"""
        
        try:
            self.logger.info("Handling escalated optimization scenario")
            
            campaign_id = escalation_context.get('campaign_id')
            escalation_reason = escalation_context.get('escalation_reason', 'Unknown')
            
            # Prepare comprehensive escalation report
            escalation_report = {
                'campaign_id': campaign_id,
                'escalation_reason': escalation_reason,
                'escalated_by': self.agent_id,
                'escalated_at': datetime.now(),
                'urgency_level': self._determine_escalation_urgency(escalation_reason),
                'recommended_actions': self._get_escalation_recommendations(escalation_reason),
                'supporting_data': escalation_context
            }
            
            # Store escalation for tracking
            escalation_key = f"escalation_{campaign_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            self.memory_system.short_term.store(escalation_key, escalation_report)
            
            return {
                'status': 'escalated',
                'escalation_report': escalation_report,
                'next_steps': 'Human intervention required',
                'handled_by': self.agent_id
            }
            
        except Exception as e:
            self.logger.error(f"Error handling escalation: {e}")
            return {'error': str(e), 'status': 'escalation_failed'}
    
    def _determine_escalation_urgency(self, escalation_reason: str) -> str:
        """Determine urgency level for escalation"""
        
        critical_keywords = ['critical', 'severe', 'anomaly', 'fraud', 'legal']
        high_keywords = ['performance', 'budget', 'conversion']
        
        reason_lower = escalation_reason.lower()
        
        if any(keyword in reason_lower for keyword in critical_keywords):
            return 'critical'
        elif any(keyword in reason_lower for keyword in high_keywords):
            return 'high'
        else:
            return 'medium'
    
    def _get_escalation_recommendations(self, escalation_reason: str) -> List[str]:
        """Get recommendations for escalation handling"""
        
        reason_lower = escalation_reason.lower()
        
        if 'performance' in reason_lower:
            return [
                'Review campaign setup and targeting',
                'Analyze competitor activity',
                'Consider pausing underperforming ad sets',
                'Evaluate creative performance'
            ]
        elif 'budget' in reason_lower:
            return [
                'Review budget allocation across campaigns',
                'Analyze cost per acquisition trends',
                'Consider budget reallocation',
                'Evaluate bid strategy effectiveness'
            ]
        elif 'anomaly' in reason_lower:
            return [
                'Investigate data quality issues',
                'Check for technical problems',
                'Review recent campaign changes',
                'Monitor for unusual patterns'
            ]
        else:
            return [
                'Conduct thorough campaign audit',
                'Review optimization history',
                'Consult with marketing team',
                'Consider external factors'
            ]
    
    async def monitor_all_campaigns(self) -> Dict[str, Any]:
        """Monitor all active campaigns for optimization opportunities"""
        
        try:
            self.logger.info("Starting comprehensive campaign monitoring")
            
            # Get all campaigns
            campaigns_df = self.data_loader.get_campaigns_data()
            campaign_daily_df = self.data_loader.get_campaign_daily_data()
            
            # Filter for active campaigns (simplified check)
            current_time = pd.Timestamp.now()
            try:
                active_campaigns = campaigns_df[
                    (campaigns_df['start_date'] <= current_time) &
                    (campaigns_df['end_date'] >= current_time)
                ]
                # If no active campaigns found, analyze all campaigns for demonstration
                if len(active_campaigns) == 0:
                    active_campaigns = campaigns_df.head(10)  # Take first 10 campaigns
                    self.logger.info("No active campaigns found, analyzing sample campaigns")
            except Exception as e:
                self.logger.error(f"Error filtering campaigns: {e}")
                active_campaigns = campaigns_df.head(10)  # Fallback to first 10
            
            monitoring_results = {
                'total_campaigns': len(active_campaigns),
                'campaigns_analyzed': 0,
                'optimizations_identified': 0,
                'escalations_created': 0,
                'campaign_reports': []
            }
            
            # Analyze each active campaign
            for _, campaign in active_campaigns.iterrows():
                campaign_id = campaign['campaign_id']
                
                try:
                    # Analyze campaign performance
                    analysis = await self._analyze_campaign_performance(campaign_id)
                    
                    if 'error' not in analysis:
                        # Generate optimizations
                        optimizations = await self._generate_campaign_optimizations(
                            campaign_id, analysis, {}
                        )
                        
                        # Count optimization opportunities
                        total_opts = sum(len(opts) for opts in optimizations.values() if isinstance(opts, list))
                        escalations = len(optimizations.get('escalations', []))
                        
                        campaign_report = {
                            'campaign_id': campaign_id,
                            'campaign_name': campaign.get('name', 'Unknown'),
                            'performance_score': analysis.get('performance_score', {}).get('overall_score', 0),
                            'optimization_opportunities': total_opts,
                            'escalations_needed': escalations,
                            'status': 'analyzed'
                        }
                        
                        monitoring_results['campaigns_analyzed'] += 1
                        monitoring_results['optimizations_identified'] += total_opts
                        monitoring_results['escalations_created'] += escalations
                        
                    else:
                        campaign_report = {
                            'campaign_id': campaign_id,
                            'campaign_name': campaign.get('name', 'Unknown'),
                            'status': 'error',
                            'error': analysis.get('error', 'Unknown error')
                        }
                    
                    monitoring_results['campaign_reports'].append(campaign_report)
                    
                except Exception as e:
                    self.logger.error(f"Error monitoring campaign {campaign_id}: {e}")
                    monitoring_results['campaign_reports'].append({
                        'campaign_id': campaign_id,
                        'status': 'error',
                        'error': str(e)
                    })
            
            # Summary statistics
            if monitoring_results['campaigns_analyzed'] > 0:
                avg_score = np.mean([
                    report.get('performance_score', 0) 
                    for report in monitoring_results['campaign_reports']
                    if 'performance_score' in report
                ])
                monitoring_results['average_performance_score'] = round(avg_score, 3)
            
            monitoring_results['monitoring_completed_at'] = datetime.now()
            monitoring_results['monitored_by'] = self.agent_id
            
            self.logger.info(f"Campaign monitoring completed: {monitoring_results['campaigns_analyzed']} campaigns analyzed")
            
            return monitoring_results
            
        except Exception as e:
            self.logger.error(f"Error in campaign monitoring: {e}")
            return {'error': str(e), 'monitored_by': self.agent_id}
    
    def get_optimization_statistics(self) -> Dict[str, Any]:
        """Get optimization performance statistics"""
        
        try:
            # Get performance data
            campaign_daily_df = self.data_loader.get_campaign_daily_data()
            
            # Calculate optimization impact (simplified)
            stats = {
                'total_campaigns_monitored': len(campaign_daily_df['campaign_id'].unique()),
                'optimization_categories': {
                    'budget': len(self.performance_predictors.get('roas', [])),
                    'targeting': len(self.industry_benchmarks),
                    'creative': 0,  # Would track creative optimizations
                    'bidding': 0   # Would track bidding optimizations
                },
                'benchmark_performance': {},
                'agent_performance': self.get_performance_metrics()
            }
            
            # Benchmark performance by industry
            for region, benchmarks in self.industry_benchmarks.items():
                stats['benchmark_performance'][region] = {
                    'ctr_benchmark': benchmarks.get('ctr', 0),
                    'roas_benchmark': benchmarks.get('roas', 0),
                    'cpl_benchmark': benchmarks.get('cpl_usd', 0)
                }
            
            return stats
            
        except Exception as e:
            self.logger.error(f"Error calculating optimization statistics: {e}")
            return {'error': str(e)}