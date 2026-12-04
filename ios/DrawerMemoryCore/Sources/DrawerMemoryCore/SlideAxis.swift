import simd

/// Thresholds of the v0 demo, in metres and degrees. They are the numbers written in issue AFFO-40.
public enum DrawerRules {
    /// More rotation than this between the closed and the open state: warn "not a straight slide".
    public static let rotationWarningDegrees = 3.0
    /// A recorded open state closer than this to the closed state cannot give a direction.
    public static let minimumTravel = 0.03
    /// The drawer counts as closed below this opening (see-through is shown then).
    public static let closedBelow = 0.01
    /// The drawer counts as changed since the last visit when its opening differs by more than this.
    public static let changedAbove = 0.02
}

/// A prismatic (sliding) joint, from two observed states of marker A in the frame of marker B.
public struct SlideAxis: Codable, Equatable {
    /// Unit vector in B's frame, from the closed state towards the open state.
    public let direction: Vec3
    /// Distance between the two recorded states, in metres.
    public let travel: Double
    /// Rotation of marker A between the two recorded states, in degrees.
    public let rotationDegrees: Double

    public init(direction: Vec3, travel: Double, rotationDegrees: Double) {
        self.direction = direction
        self.travel = travel
        self.rotationDegrees = rotationDegrees
    }

    public var isStraightSlide: Bool { rotationDegrees <= DrawerRules.rotationWarningDegrees }
}

public enum SlideAxisError: Error, Equatable {
    /// The two recorded states are too close together to give a direction.
    case tooShort(travel: Double)
}

/// "Motion axis from two states" (method A of the plan): the joint direction is the normalised difference of
/// the two positions of the moving part, the range is its length.
public enum SlideFit {
    public static func fit(closed: Mat4, open: Mat4,
                           minimumTravel: Double = DrawerRules.minimumTravel) -> Result<SlideAxis, SlideAxisError> {
        let delta = Rigid.translation(open) - Rigid.translation(closed)
        let travel = simd_length(delta)
        guard travel >= minimumTravel else { return .failure(.tooShort(travel: travel)) }
        let rotation = Rigid.rotationAngleDegrees(from: closed, to: open)
        return .success(SlideAxis(direction: delta / travel, travel: travel, rotationDegrees: rotation))
    }

    /// Signed opening: how far marker A is now from its closed position, along the axis (metres).
    public static func opening(current: Mat4, closed: Mat4, axis: Vec3) -> Double {
        simd_dot(Rigid.translation(current) - Rigid.translation(closed), axis)
    }

    /// Distance of marker A from the axis line through its closed position (metres); a tracking-quality figure.
    public static func offAxisDistance(current: Mat4, closed: Mat4, axis: Vec3) -> Double {
        let delta = Rigid.translation(current) - Rigid.translation(closed)
        return simd_length(delta - simd_dot(delta, axis) * axis)
    }

    public static func isClosed(_ opening: Double) -> Bool { opening < DrawerRules.closedBelow }

    public static func hasChanged(remembered: Double, current: Double) -> Bool {
        abs(current - remembered) > DrawerRules.changedAbove
    }
}

/// Exponential smoothing of the live opening, so that the label does not flicker with marker jitter.
public struct OpeningFilter: Equatable {
    /// Weight of a new sample, in (0, 1]; 1 means no smoothing.
    public let alpha: Double
    public let value: Double?

    public init(alpha: Double, value: Double? = nil) {
        self.alpha = min(1, max(0.01, alpha))
        self.value = value
    }

    public func updated(with sample: Double) -> OpeningFilter {
        guard let previous = value else { return OpeningFilter(alpha: alpha, value: sample) }
        return OpeningFilter(alpha: alpha, value: previous + alpha * (sample - previous))
    }
}
