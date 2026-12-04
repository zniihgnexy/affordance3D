import DrawerMemoryCore
import SwiftUI

/// The 2D text of the overlay, placed at projected 3D points in the AR view's full-screen coordinates: the state
/// label, the "Inside (seen …)" label and the history card. Nothing here takes taps.
struct OverlayLabels: View {
    static let cardGap: CGFloat = 22

    let labels: [ScreenLabel]
    let card: CardModel?

    var body: some View {
        ZStack {
            if let card {
                Path { path in
                    path.move(to: card.edgePoint)
                    path.addLine(to: card.labelPoint)
                }
                .stroke(.white, style: StrokeStyle(lineWidth: 2, lineCap: .round))
                .shadow(radius: 1)
                HistoryCardView(card: card)
                    .frame(width: 330, height: 400, alignment: .bottom)
                    .position(x: card.labelPoint.x, y: card.labelPoint.y - Self.cardGap - 200)
            }
            ForEach(labels) { label in
                Text(label.text)
                    .font(.system(size: label.kind == .state ? 19 : 15, weight: .semibold, design: .rounded))
                    .foregroundStyle(.white)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 6)
                    .background(label.kind == .state ? Color(uiColor: Palette.orange) : Color.black.opacity(0.6),
                                in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                    .fixedSize()
                    .position(label.point)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .ignoresSafeArea()
        .allowsHitTesting(false)
    }
}

/// "Drawer history": white, rounded, shadowed; the change made while away in orange.
struct HistoryCardView: View {
    let card: CardModel

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(HistoryCard.title).font(.system(size: 15, weight: .bold))
            ForEach(Array(card.rows.enumerated()), id: \.offset) { _, row in
                HStack(spacing: 8) {
                    Text(row.time).font(.system(size: 13, design: .monospaced))
                    Text(row.state).font(.system(size: 13, weight: .semibold)).frame(width: 100, alignment: .leading)
                    Text(row.note).font(.system(size: 13))
                }
                .foregroundStyle(row.isHighlighted ? Color(uiColor: Palette.orange) : Color.black)
            }
            if let footer = card.footer {
                Text(footer).font(.system(size: 12).italic()).foregroundStyle(.gray)
            }
        }
        .padding(12)
        .background(.white, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
        .shadow(color: .black.opacity(0.3), radius: 8, y: 3)
        .fixedSize()
    }
}
