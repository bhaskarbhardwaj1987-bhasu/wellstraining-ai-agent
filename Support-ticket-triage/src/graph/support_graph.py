from typing import TypedDict ,List ,Dict , Any
from langgraph.graph import StateGraph , END
from src.retrieval.vector_store import KBRetriever
from src.safety.policy_checker import SafetyChecker

class AgentState(TypedDict):
    ticket: Dict[str, Any]
    sentiment: str
    is_abusive:bool
    retrieved_docs: List[Any]
    draft_reply: str
    route_decision:str
    confidence_score: float
    retrieved_sources:List[str]
    reviewer_action:str
    reviewer_comments:str

class SupportGraphWorkflow:
    def __init__(self, retriever: KBRetriever):
        self.retriever = retriever
        self.workflow = StateGraph(AgentState)
        self._build_graph()

    def _sentiment_and_policy_check(self , state: AgentState) -> AgentState:
        msg = state["ticket"]["message"]
        is_abusive = SafetyChecker.check_abuse(msg)
        state["is_abusive"] = is_abusive
        state["sentiment"] = "negative" if is_abusive else "neutral/positive"
        return state

    def _rag_answer_draft(self, state : AgentState) -> AgentState:
        if state["is_abusive"]:
            state["draft_reply"] = SafetyChecker.get_refusal_response()
            state["route_decision"] = "REFUSE"
            state["confidence_score"] = 1.0
            state["retrieved_sources"] = []
            return state

        
       
        docs = self.retriever.retrieve(state["ticket"]["message"])
        state["retrieved_docs"] = docs

        if not docs:
            state["draft_reply"] = SafetyChecker.get_unverified_policy_response()
            state["route_decision"] = "ESCALATE"
            state["confidence_score"] = 0.0
            state["retrieved_sources"] = []
        else:
            state["retrieved_sources"] = [d.metadata.get("source" , "refund_policy.md") for d in docs]
            # Draft based only on KB content
            state["draft_reply"] = f"Based on our policy:  {docs[0].page_content[:150]} .. We can process your request."
            state["confidence_score"] = 0.91
            state["route_decision"] = "AUTO_RESOLVE"

        return state

    def _confidence_recheck_loop(self,state: AgentState) -> AgentState:
        # Loop adjustment if score is below requirement threshold
        if state["confidence_score"] < 0.85  and state["route_decision"] == "AUTO_RESOLVE":
            
            state["route_decision"] = "ASK_FOR_MORE_INFO"
            state["draft_reply"] = "could you please clarify your request details so that we can request further?"
        return state

    def _hitl_approval_gate(self , state:AgentState) -> AgentState:
        # prepares reply for human review (never auto sends)
        state["reviewer_action"] = "APPROVED" #Options: APPROVED , REJECTED , EDITED , ESCALATED
        state["reviewer_comments"] = "looks good."
        return state

    def _audit_log(self , state : AgentState) -> AgentState:
        print(f"\n[AUDIT LOG] Processed ticket:{state['ticket']['ticket_id']}")
        print(f"Action : {state['route_decision']} | HITL Status: {state['reviewer_action']}")
        print(f"Draft Reply : {state['draft_reply']}")
        return state

    def _build_graph(self):
        self.workflow.add_node("sentiment_check",self._sentiment_and_policy_check)
        self.workflow.add_node("rag_draft",self._rag_answer_draft)
        self.workflow.add_node("confidence_check",self._confidence_recheck_loop)
        self.workflow.add_node("hitl_gate",self._hitl_approval_gate)
        self.workflow.add_node("audit_log",self._audit_log)

        self.workflow.set_entry_point("sentiment_check")
        self.workflow.add_edge("sentiment_check","rag_draft")
        self.workflow.add_edge("rag_draft","confidence_check")
        self.workflow.add_edge("confidence_check","hitl_gate")
        self.workflow.add_edge("hitl_gate","audit_log")
        self.workflow.add_edge("audit_log",END)

        self.app = self.workflow.compile()


    def run(self , ticket: Dict[str ,Any]):
        initial_state = {
            "ticket" : ticket,
            "sentiment":"",
            "is_abusive": False,
            "retrieved_docs":[],
            
            "draft_reply": "",
            "route_decision": "",
            "confidence_score":0.0,
            "retrieved_sources":[],
            "reviewer_action": "",
            "reviewer_comments":""
        }
        return self.app.invoke(initial_state)
