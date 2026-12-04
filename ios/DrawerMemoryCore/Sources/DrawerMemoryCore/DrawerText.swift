import Foundation

/// The English texts drawn in AR (they go into the paper video). Buttons and prompts are Chinese, in the app.
public enum DrawerText {
    public static let versionBanner = "v0: drawer measured with printed markers"

    /// Whole centimetres for display; small negative openings (pushed in, or jitter) read as 0.
    public static func centimetres(_ metres: Double) -> Int { max(0, Int((metres * 100).rounded())) }

    /// "Drawer: closed → opened 23 cm" when the drawer changed since the last visit, else
    /// "Drawer: closed (unchanged)" or "Drawer: open 20 cm (unchanged)".
    public static func stateLabel(remembered: Double, current: Double) -> String {
        let before = SlideFit.isClosed(remembered) ? "closed" : "open \(centimetres(remembered)) cm"
        guard SlideFit.hasChanged(remembered: remembered, current: current) else {
            return "Drawer: \(before) (unchanged)"
        }
        let now: String
        if SlideFit.isClosed(current) {
            now = "closed"
        } else {
            now = "\(SlideFit.isClosed(remembered) ? "opened" : "open") \(centimetres(current)) cm"
        }
        return "Drawer: \(before) → \(now)"
    }

    /// First visit, once the axis is known: "Drawer: closed" or "Drawer: open 23 cm".
    public static func currentLabel(opening: Double) -> String {
        SlideFit.isClosed(opening) ? "Drawer: closed" : "Drawer: open \(centimetres(opening)) cm"
    }

    /// "closed" or "opened 20 cm", for the history card.
    public static func stateWord(_ opening: Double) -> String {
        SlideFit.isClosed(opening) ? "closed" : "opened \(centimetres(opening)) cm"
    }

    /// "09:02" in the given time zone (the phone's by default).
    public static func clock(_ date: Date, timeZone: TimeZone = .current) -> String {
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = timeZone
        let parts = calendar.dateComponents([.hour, .minute], from: date)
        return String(format: "%02d:%02d", parts.hour ?? 0, parts.minute ?? 0)
    }

    /// "Inside (seen 09:02)", with the snapshot time.
    public static func insideLabel(seenAt: Date, timeZone: TimeZone = .current) -> String {
        "Inside (seen \(clock(seenAt, timeZone: timeZone)))"
    }
}
