export interface AgentCard {
  title?: string;
  book?: string | number;
  page?: string | number;
  text?: string;
  images?: string[];
  video?: string;
}

export function EvidenceCards({ cards }: { cards: AgentCard[] }) {
  return (
    <div className="agent-cards">
      {cards.map((card, index) => (
        <article className="agent-card" key={`${card.title || "card"}-${index}`}>
          {card.video ? (
            <video className="agent-card-video" src={card.video} controls preload="metadata" />
          ) : card.images?.[0] && (
            <img className="agent-card-image" src={card.images[0]} loading="lazy" alt={card.title || "词典插图"} />
          )}
          <div className="agent-card-body">
            <div className="agent-card-meta">
              {card.book ? `第 ${card.book} 册` : "已审核词典"}{card.page ? ` · 第 ${card.page} 页` : ""}
            </div>
            <div className="agent-card-name">{card.title || ""}</div>
            {card.text && <p className="agent-card-desc">{card.text}</p>}
          </div>
        </article>
      ))}
    </div>
  );
}
