import axios from 'axios';

const API = '/api';

export const sendMessage = (message, sessionId, userEmail) =>
  axios.post(`${API}/chat`, { message, session_id: sessionId, user_email: userEmail }).then(r => r.data);

export const getTickets = () =>
  axios.get(`${API}/tickets`).then(r => r.data);

export const updateTicketStatus = (id, status) =>
  axios.patch(`${API}/tickets/${id}/status`, { status }).then(r => r.data);
