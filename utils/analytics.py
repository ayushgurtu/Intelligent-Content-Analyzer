import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any
from datetime import datetime, timedelta
import numpy as np
from .response_scorer import ResponseScore


class ResponseAnalytics:
    """Analytics dashboard for RAG response quality tracking."""
    
    def __init__(self):
        self.session_scores = []
        self.session_queries = []
        self.session_contexts = []
        
    def add_response(self, query: str, score: ResponseScore, contexts: List[Dict[str, Any]]):
        """Add a response score to the analytics."""
        self.session_scores.append({
            'timestamp': datetime.now(),
            'query': query,
            'overall_score': score.overall_score,
            'relevance_score': score.relevance_score,
            'coherence_score': score.coherence_score,
            'completeness_score': score.completeness_score,
            'confidence_score': score.confidence_score,
            'word_count': score.detailed_metrics.get('word_count', 0),
            'sentence_count': score.detailed_metrics.get('sentence_count', 0),
            'context_count': score.detailed_metrics.get('context_count', 0),
            'source_diversity': score.detailed_metrics.get('source_diversity', 0),
            'avg_context_score': score.detailed_metrics.get('avg_context_score', 0.0)
        })
        self.session_queries.append(query)
        self.session_contexts.extend(contexts)
    
    def get_session_summary(self) -> Dict[str, Any]:
        """Get summary statistics for the current session."""
        if not self.session_scores:
            return {}
        
        df = pd.DataFrame(self.session_scores)
        
        return {
            'total_queries': len(df),
            'avg_overall_score': df['overall_score'].mean(),
            'avg_relevance': df['relevance_score'].mean(),
            'avg_coherence': df['coherence_score'].mean(),
            'avg_completeness': df['completeness_score'].mean(),
            'avg_confidence': df['confidence_score'].mean(),
            'avg_word_count': df['word_count'].mean(),
            'avg_sentence_count': df['sentence_count'].mean(),
            'avg_context_count': df['context_count'].mean(),
            'avg_source_diversity': df['source_diversity'].mean(),
            'best_score': df['overall_score'].max(),
            'worst_score': df['overall_score'].min(),
            'score_std': df['overall_score'].std()
        }
    
    def render_analytics_dashboard(self):
        """Render the analytics dashboard in Streamlit."""
        if not self.session_scores:
            st.info("No responses scored yet. Ask some questions to see analytics!")
            return
        
        st.markdown("### 📊 Response Analytics Dashboard")
        
        # Summary metrics
        summary = self.get_session_summary()
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Queries", summary['total_queries'])
        with col2:
            st.metric("Avg Overall Score", f"{summary['avg_overall_score']:.2f}")
        with col3:
            st.metric("Best Score", f"{summary['best_score']:.2f}")
        with col4:
            st.metric("Score Std Dev", f"{summary['score_std']:.2f}")
        
        # Score distribution
        df = pd.DataFrame(self.session_scores)
        
        # Score trends over time
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Overall score trend
        axes[0, 0].plot(df.index, df['overall_score'], marker='o', linewidth=2, markersize=6)
        axes[0, 0].set_title('Overall Score Trend')
        axes[0, 0].set_xlabel('Query Number')
        axes[0, 0].set_ylabel('Overall Score')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].set_ylim(0, 1)
        
        # Score distribution histogram
        axes[0, 1].hist(df['overall_score'], bins=10, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0, 1].set_title('Score Distribution')
        axes[0, 1].set_xlabel('Overall Score')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Individual score components
        score_components = ['relevance_score', 'coherence_score', 'completeness_score', 'confidence_score']
        score_means = [df[col].mean() for col in score_components]
        score_labels = ['Relevance', 'Coherence', 'Completeness', 'Confidence']
        
        bars = axes[1, 0].bar(score_labels, score_means, color=['#ff9999', '#66b3ff', '#99ff99', '#ffcc99'])
        axes[1, 0].set_title('Average Score Components')
        axes[1, 0].set_ylabel('Average Score')
        axes[1, 0].set_ylim(0, 1)
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, value in zip(bars, score_means):
            axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                           f'{value:.2f}', ha='center', va='bottom')
        
        # Response length vs score correlation
        axes[1, 1].scatter(df['word_count'], df['overall_score'], alpha=0.6, s=50)
        axes[1, 1].set_title('Response Length vs Score')
        axes[1, 1].set_xlabel('Word Count')
        axes[1, 1].set_ylabel('Overall Score')
        axes[1, 1].grid(True, alpha=0.3)
        
        # Add correlation coefficient
        correlation = df['word_count'].corr(df['overall_score'])
        axes[1, 1].text(0.05, 0.95, f'Correlation: {correlation:.2f}', 
                        transform=axes[1, 1].transAxes, 
                        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
        
        plt.tight_layout()
        st.pyplot(fig)
        
        # Detailed metrics table
        st.markdown("### 📈 Detailed Metrics")
        
        # Create a summary table
        metrics_data = {
            'Metric': ['Overall Score', 'Relevance', 'Coherence', 'Completeness', 'Confidence'],
            'Average': [f"{summary['avg_overall_score']:.3f}", 
                       f"{summary['avg_relevance']:.3f}",
                       f"{summary['avg_coherence']:.3f}",
                       f"{summary['avg_completeness']:.3f}",
                       f"{summary['avg_confidence']:.3f}"],
            'Best': [f"{summary['best_score']:.3f}",
                    f"{df['relevance_score'].max():.3f}",
                    f"{df['coherence_score'].max():.3f}",
                    f"{df['completeness_score'].max():.3f}",
                    f"{df['confidence_score'].max():.3f}"],
            'Worst': [f"{summary['worst_score']:.3f}",
                     f"{df['relevance_score'].min():.3f}",
                     f"{df['coherence_score'].min():.3f}",
                     f"{df['completeness_score'].min():.3f}",
                     f"{df['confidence_score'].min():.3f}"]
        }
        
        metrics_df = pd.DataFrame(metrics_data)
        st.dataframe(metrics_df, use_container_width=True)
        
        # Query analysis
        st.markdown("### 🔍 Query Analysis")
        
        # Show recent queries with scores
        recent_queries = df.tail(5)[['query', 'overall_score', 'relevance_score', 'coherence_score']].copy()
        recent_queries.columns = ['Query', 'Overall Score', 'Relevance', 'Coherence']
        recent_queries['Query'] = recent_queries['Query'].str[:50] + '...'  # Truncate long queries
        
        st.dataframe(recent_queries, use_container_width=True)
        
        # Performance insights
        st.markdown("### 💡 Performance Insights")
        
        insights = []
        
        # Score quality assessment
        if summary['avg_overall_score'] >= 0.8:
            insights.append("🟢 **Excellent Performance**: Your responses are consistently high quality!")
        elif summary['avg_overall_score'] >= 0.6:
            insights.append("🟡 **Good Performance**: Responses are generally good with room for improvement.")
        elif summary['avg_overall_score'] >= 0.4:
            insights.append("🟠 **Fair Performance**: Consider improving response quality.")
        else:
            insights.append("🔴 **Needs Improvement**: Focus on enhancing response relevance and completeness.")
        
        # Component analysis
        if summary['avg_relevance'] < 0.5:
            insights.append("⚠️ **Relevance**: Consider using more specific queries or better context retrieval.")
        
        if summary['avg_coherence'] < 0.5:
            insights.append("⚠️ **Coherence**: Try to structure responses more clearly with better transitions.")
        
        if summary['avg_completeness'] < 0.5:
            insights.append("⚠️ **Completeness**: Responses may be missing key information. Consider longer responses.")
        
        if summary['avg_confidence'] < 0.5:
            insights.append("⚠️ **Confidence**: Source reliability could be improved. Check document quality.")
        
        # Length analysis
        if summary['avg_word_count'] < 50:
            insights.append("📝 **Response Length**: Consider providing more detailed responses.")
        elif summary['avg_word_count'] > 300:
            insights.append("📝 **Response Length**: Responses might be too verbose. Consider being more concise.")
        
        for insight in insights:
            st.markdown(insight)
    
    def export_session_data(self) -> Dict[str, Any]:
        """Export session data for external analysis."""
        return {
            'session_scores': self.session_scores,
            'session_queries': self.session_queries,
            'session_contexts': self.session_contexts,
            'summary': self.get_session_summary(),
            'export_timestamp': datetime.now().isoformat()
        }
    
    def clear_session_data(self):
        """Clear all session data."""
        self.session_scores = []
        self.session_queries = []
        self.session_contexts = []
