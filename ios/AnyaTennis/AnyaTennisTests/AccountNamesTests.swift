// What the home screen calls the player, and what counts as confirming a deletion.
import XCTest
@testable import AnyaTennis

final class AccountNamesTests: XCTestCase {
    func testGreeting() {
        XCTAssertEqual(AccountNames.greeting(name: "Sam Player", email: "x@example.com"), "Hi, Sam")
        XCTAssertEqual(AccountNames.greeting(name: "  Sam\tPlayer ", email: nil), "Hi, Sam")
        XCTAssertEqual(AccountNames.greeting(name: nil, email: "sam.player@example.com"), "Hi, sam.player")
        XCTAssertEqual(AccountNames.greeting(name: " ", email: " sam@example.com "), "Hi, sam")
        XCTAssertEqual(AccountNames.greeting(name: nil, email: "x7k2@privaterelay.appleid.com"), "Hi there")
        XCTAssertEqual(AccountNames.greeting(name: "Sam", email: "x7k2@privaterelay.appleid.com"), "Hi, Sam")
        XCTAssertEqual(AccountNames.greeting(name: nil, email: ""), "Hi there")
    }

    @MainActor func testDeleteNeedsTheWord() {
        XCTAssertTrue(DeleteAccountView.confirms(" delete "))
        for wrong in ["", "DELET", "DELETE ME", "yes"] { XCTAssertFalse(DeleteAccountView.confirms(wrong)) }
    }
}
