import simd
import Testing
@testable import DrawerMemoryCore

@Suite("Slide axis from two states, opening, change")
struct SlideAxisTests {
    @Test("axis from a closed and an open state is the normalised displacement")
    func axisFromTwoStates() throws {
        let axis = try SlideFit.fit(closed: Fixture.closedA, open: Fixture.opened(0.31)).get()
        #expect(Fixture.near(axis.direction, Fixture.slideDirection, 1e-12))
        #expect(Fixture.near(axis.travel, 0.31, 1e-12))
        #expect(axis.rotationDegrees < 1e-6)
        #expect(axis.isStraightSlide)
    }

    @Test("axis direction stays within a degree under 2 mm of noise on a 30 cm pull")
    func axisToleratesNoise() throws {
        let noisy = Fixture.opened(0.30, lateral: Vec3(0.002, -0.002, 0.002))
        let axis = try SlideFit.fit(closed: Fixture.closedA, open: noisy).get()
        let degrees = acos(simd_dot(axis.direction, Fixture.slideDirection)) * 180 / .pi
        #expect(degrees < 1)
    }

    @Test("rotation above about 3 degrees warns: not a straight slide",
          arguments: [(0.0, true), (2.9, true), (3.1, false), (8.0, false)])
    func rotationWarning(extra: Double, straight: Bool) throws {
        let axis = try SlideFit.fit(closed: Fixture.closedA, open: Fixture.opened(0.25, extraDegrees: extra)).get()
        #expect(Fixture.near(axis.rotationDegrees, extra, 1e-5))
        #expect(axis.isStraightSlide == straight)
    }

    @Test("an open state too close to the closed one gives no axis")
    func tooShortTravel() {
        let result = SlideFit.fit(closed: Fixture.closedA, open: Fixture.opened(0.02))
        guard case .failure(.tooShort(let travel)) = result else {
            Issue.record("expected tooShort, got \(result)")
            return
        }
        #expect(Fixture.near(travel, 0.02, 1e-12))
    }

    @Test("opening is the displacement projected on the axis; off-axis drift is reported separately")
    func openingProjection() {
        let lateral = Vec3(0, 0.004, 0)   // up, perpendicular to the slide in the fixture
        let now = Fixture.opened(0.23, lateral: lateral)
        let d = SlideFit.opening(current: now, closed: Fixture.closedA, axis: Fixture.slideDirection)
        #expect(Fixture.near(d, 0.23, 1e-12))
        let off = SlideFit.offAxisDistance(current: now, closed: Fixture.closedA, axis: Fixture.slideDirection)
        #expect(Fixture.near(off, 0.004, 1e-12))
        let pushedIn = SlideFit.opening(current: Fixture.opened(-0.005), closed: Fixture.closedA,
                                        axis: Fixture.slideDirection)
        #expect(Fixture.near(pushedIn, -0.005, 1e-12))
    }

    @Test("closed below 1 cm", arguments: [(0.0, true), (0.009, true), (0.011, false), (-0.004, true)])
    func closedThreshold(opening: Double, closed: Bool) {
        #expect(SlideFit.isClosed(opening) == closed)
    }

    @Test("changed when the opening differs by more than 2 cm",
          arguments: [(0.0, 0.019, false), (0.0, 0.021, true), (0.20, 0.185, false), (0.20, 0.0, true)])
    func changeThreshold(remembered: Double, current: Double, changed: Bool) {
        #expect(SlideFit.hasChanged(remembered: remembered, current: current) == changed)
    }

    @Test("the filter starts at the first sample and converges")
    func openingFilter() {
        var filter = OpeningFilter(alpha: 0.5).updated(with: 0.10)
        #expect(filter.value == 0.10)
        filter = filter.updated(with: 0.20)
        #expect(Fixture.near(filter.value!, 0.15))
        for _ in 0..<40 { filter = filter.updated(with: 0.20) }
        #expect(Fixture.near(filter.value!, 0.20, 1e-9))
        #expect(OpeningFilter(alpha: 5).alpha == 1)
    }
}
