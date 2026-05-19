import React, { useState, useRef, useEffect } from 'react';
import { sendMessage } from '../services/api';
import { v4 as uuidv4 } from 'uuid';

const PRIORITY_COLOR = { CRITICAL:'#dc2626', HIGH:'#ea580c', MEDIUM:'#ca8a04', LOW:'#16a34a' };
const CATEGORY_ICON  = { BILLING:'💳', TECHNICAL:'🔧', ACCOUNT:'👤', SHIPPING:'📦', RETURNS:'↩️', GENERAL:'💬' };

const ConfidenceBar = ({ value }) => (
  <div style={{ display:'flex', alignItems:'center', gap:6 }}>
    <div style={{ flex:1, height:4, background:'#e5e7eb', borderRadius:2 }}>
      <div style={{ width:`${value*100}%`, height:4, background: value>=0.8?'#16a34a':value>=0.6?'#ca8a04':'#dc2626', borderRadius:2 }}/>
    </div>
    <span style={{ fontSize:10, color:'#6b7280', minWidth:32 }}>{Math.round(value*100)}%</span>
  </div>
);

export default function Chat() {
  const [messages, setMessages]   = useState([{ id:0, role:'assistant', content:"Hi! I'm your AI support assistant powered by TensorFlow + OpenAI. How can I help you today?" }]);
  const [input, setInput]         = useState('');
  const [loading, setLoading]     = useState(false);
  const [sessionId]               = useState(() => uuidv4());
  const [userEmail, setUserEmail] = useState('');
  const [emailSet, setEmailSet]   = useState(false);
  const [lastTicket, setLastTicket] = useState(null);
  const bottomRef = useRef(null);

  useEffect(() => { bottomRef.current?.scrollIntoView({ behavior:'smooth' }); }, [messages]);

  const handleSend = async () => {
    if (!input.trim() || loading) return;
    setMessages(prev => [...prev, { id:Date.now(), role:'user', content:input }]);
    setInput('');
    setLoading(true);
    try {
      const data = await sendMessage(input, sessionId, userEmail);
      setLastTicket(data);
      setMessages(prev => [...prev, { id:Date.now()+1, role:'assistant', content:data.reply, ticket:data }]);
    } catch {
      setMessages(prev => [...prev, { id:Date.now()+1, role:'assistant', content:'Sorry, something went wrong. Please try again.' }]);
    } finally { setLoading(false); }
  };

  if (!emailSet) return (
    <div style={S.screen}>
      <div style={S.card}>
        <div style={{ fontSize:48, textAlign:'center' }}>🤖</div>
        <h2 style={S.cardTitle}>AI Support Chat</h2>
        <p style={S.cardSub}>Powered by TensorFlow · OpenAI · Pinecone</p>
        <input style={S.emailInput} type="email" placeholder="your@email.com" value={userEmail}
          onChange={e => setUserEmail(e.target.value)} onKeyDown={e => e.key==='Enter' && userEmail && setEmailSet(true)} />
        <button style={S.emailBtn} onClick={() => userEmail && setEmailSet(true)}>Start Chat →</button>
      </div>
    </div>
  );

  return (
    <div style={S.container}>
      {/* Header */}
      <div style={S.header}>
        <span style={{ fontSize:28 }}>🤖</span>
        <div>
          <div style={{ fontWeight:700, fontSize:16 }}>AI Support Assistant</div>
          <div style={{ fontSize:11, opacity:0.8 }}>TensorFlow · OpenAI · Pinecone · Redis</div>
        </div>
        {lastTicket && (
          <div style={{ marginLeft:'auto', display:'flex', gap:8, alignItems:'center' }}>
            <span style={{ background:'rgba(255,255,255,0.15)', borderRadius:20, padding:'3px 10px', fontSize:12 }}>
              {CATEGORY_ICON[lastTicket.final_category]} {lastTicket.final_category}
            </span>
            <span style={{ color: PRIORITY_COLOR[lastTicket.priority], fontWeight:700, fontSize:12 }}>
              ● {lastTicket.priority}
            </span>
          </div>
        )}
      </div>

      {/* Messages */}
      <div style={S.messages}>
        {messages.map(msg => (
          <div key={msg.id} style={msg.role==='user' ? S.userRow : S.assistantRow}>
            {msg.role==='assistant' && <span style={S.avatar}>🤖</span>}
            <div style={msg.role==='user' ? S.userBubble : S.assistantBubble}>
              <p style={{ margin:0, lineHeight:1.5, fontSize:14 }}>{msg.content}</p>

              {/* AI metadata panel */}
              {msg.ticket && (
                <div style={S.metaPanel}>
                  {/* TensorFlow result */}
                  <div style={S.metaRow}>
                    <span style={S.metaLabel}>🧠 TensorFlow</span>
                    <span style={S.metaBadge}>{CATEGORY_ICON[msg.ticket.tf_category]} {msg.ticket.tf_category}</span>
                    <div style={{ flex:1, minWidth:80 }}>
                      <ConfidenceBar value={msg.ticket.tf_confidence} />
                    </div>
                  </div>
                  {/* OpenAI refined */}
                  {msg.ticket.final_category !== msg.ticket.tf_category && (
                    <div style={S.metaRow}>
                      <span style={S.metaLabel}>✨ OpenAI refined</span>
                      <span style={{ ...S.metaBadge, background:'#fef3c7', color:'#92400e' }}>
                        {CATEGORY_ICON[msg.ticket.final_category]} {msg.ticket.final_category}
                      </span>
                    </div>
                  )}
                  {/* Pinecone match */}
                  {msg.ticket.similar_ticket_id && (
                    <div style={S.metaRow}>
                      <span style={S.metaLabel}>📌 Pinecone match</span>
                      <span style={{ ...S.metaBadge, background:'#ede9fe', color:'#5b21b6' }}>
                        #{msg.ticket.similar_ticket_id} · {Math.round(msg.ticket.similarity_score*100)}% similar
                      </span>
                    </div>
                  )}
                  {/* Routing */}
                  <div style={S.metaRow}>
                    <span style={S.metaLabel}>📨 Routed to</span>
                    <span style={{ fontSize:11, color:'#6b7280' }}>{msg.ticket.assigned_to}</span>
                    <span style={{ ...S.metaBadge, background: PRIORITY_COLOR[msg.ticket.priority]+'20', color: PRIORITY_COLOR[msg.ticket.priority] }}>
                      {msg.ticket.priority}
                    </span>
                    <span style={{ fontSize:11, color:'#9ca3af' }}>🎫 #{msg.ticket.ticket_id}</span>
                  </div>
                </div>
              )}
            </div>
            {msg.role==='user' && <span style={S.avatar}>👤</span>}
          </div>
        ))}
        {loading && (
          <div style={S.assistantRow}>
            <span style={S.avatar}>🤖</span>
            <div style={S.assistantBubble}><span style={{ color:'#9ca3af', fontStyle:'italic' }}>Processing with TensorFlow + OpenAI...</span></div>
          </div>
        )}
        <div ref={bottomRef} />
      </div>

      {/* Input */}
      <div style={S.inputArea}>
        <input style={S.input} value={input} onChange={e => setInput(e.target.value)}
          onKeyDown={e => e.key==='Enter' && handleSend()}
          placeholder="Describe your issue..." disabled={loading} />
        <button style={{ ...S.sendBtn, opacity: loading||!input.trim()?0.5:1 }}
          onClick={handleSend} disabled={loading||!input.trim()}>
          {loading ? '...' : '➤'}
        </button>
      </div>
    </div>
  );
}

const S = {
  container: { display:'flex', flexDirection:'column', height:'100vh', background:'#f0f2f5', fontFamily:'system-ui,sans-serif' },
  header: { background:'#1e40af', color:'#fff', padding:'14px 20px', display:'flex', alignItems:'center', gap:12, boxShadow:'0 2px 8px rgba(0,0,0,0.2)' },
  messages: { flex:1, overflowY:'auto', padding:'20px 16px', display:'flex', flexDirection:'column', gap:14 },
  userRow: { display:'flex', justifyContent:'flex-end', alignItems:'flex-end', gap:8 },
  assistantRow: { display:'flex', justifyContent:'flex-start', alignItems:'flex-end', gap:8 },
  avatar: { fontSize:22, flexShrink:0 },
  userBubble: { background:'#1e40af', color:'#fff', borderRadius:'18px 18px 4px 18px', padding:'12px 16px', maxWidth:'68%' },
  assistantBubble: { background:'#fff', color:'#1f2937', borderRadius:'18px 18px 18px 4px', padding:'12px 16px', maxWidth:'72%', boxShadow:'0 1px 4px rgba(0,0,0,0.08)' },
  metaPanel: { marginTop:10, paddingTop:10, borderTop:'1px solid #e5e7eb', display:'flex', flexDirection:'column', gap:6 },
  metaRow: { display:'flex', alignItems:'center', gap:8, flexWrap:'wrap' },
  metaLabel: { fontSize:11, color:'#6b7280', minWidth:100 },
  metaBadge: { background:'#eff6ff', color:'#1e40af', borderRadius:20, padding:'2px 8px', fontSize:11, fontWeight:600, whiteSpace:'nowrap' },
  inputArea: { background:'#fff', padding:'14px 16px', display:'flex', gap:10, borderTop:'1px solid #e5e7eb' },
  input: { flex:1, padding:'11px 16px', borderRadius:24, border:'2px solid #e5e7eb', fontSize:14, outline:'none' },
  sendBtn: { padding:'11px 20px', background:'#1e40af', color:'#fff', border:'none', borderRadius:24, fontSize:16, cursor:'pointer' },
  screen: { display:'flex', alignItems:'center', justifyContent:'center', height:'100vh', background:'#f0f2f5' },
  card: { background:'#fff', borderRadius:16, padding:40, width:360, boxShadow:'0 4px 24px rgba(0,0,0,0.1)', textAlign:'center' },
  cardTitle: { margin:'8px 0 4px', color:'#1e40af' },
  cardSub: { color:'#6b7280', fontSize:13, marginBottom:24 },
  emailInput: { width:'100%', padding:'11px 14px', borderRadius:8, border:'2px solid #e5e7eb', fontSize:14, marginBottom:14, boxSizing:'border-box' },
  emailBtn: { width:'100%', padding:'11px', background:'#1e40af', color:'#fff', border:'none', borderRadius:8, fontSize:15, fontWeight:600, cursor:'pointer' },
};
