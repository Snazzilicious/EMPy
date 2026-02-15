
// groupnames = [ 'MainBody, Panel1, Panel2, Panel3, Panel4, Top, LowerInner1, LowerInner2, Stripe1, Stripe2' ]

Mesh.SaveAll=1;

scale = 0.1;

pi = 3.14159265359;

radius = 1.0;
center_offset = 0.75*radius;

rise = 0.0;

Point(1) = { -center_offset, 0.0, rise, scale };
Point(11) = { center_offset, 0.0, rise, scale };

angle = Acos( center_offset / radius );
Point(2) = { radius*Cos(angle)-center_offset, radius*Sin(angle), rise, scale };

angle = pi/2.0;
Point(3) = { radius*Cos(angle)-center_offset, radius*Sin(angle), rise, scale };
Point(13) = { -radius*Cos(angle)+center_offset, radius*Sin(angle), rise, scale };

angle += pi/6.0;
Point(4) = { radius*Cos(angle)-center_offset, radius*Sin(angle), rise, scale };
Point(14) = { -radius*Cos(angle)+center_offset, radius*Sin(angle), rise, scale };

angle = pi;
Point(5) = { radius*Cos(angle)-center_offset, radius*Sin(angle), rise, scale };
Point(15) = { -radius*Cos(angle)+center_offset, radius*Sin(angle), rise, scale };

angle = pi + (pi/2.0) - (pi/6.0);
Point(6) = { radius*Cos(angle)-center_offset, radius*Sin(angle), rise, scale };
Point(16) = { -radius*Cos(angle)+center_offset, radius*Sin(angle), rise, scale };

angle = pi + (pi/2.0);
Point(7) = { radius*Cos(angle)-center_offset, radius*Sin(angle), rise, scale };
Point(17) = { -radius*Cos(angle)+center_offset, radius*Sin(angle), rise, scale };

angle = 2*pi - Acos( center_offset / radius );
Point(8) = { radius*Cos(angle)-center_offset, radius*Sin(angle), rise, scale };






rise = 0.2;

Point(21) = { -center_offset, 0.0, rise, scale };
Point(31) = { center_offset, 0.0, rise, scale };

angle = Acos( center_offset / radius );
Point(22) = { radius*Cos(angle)-center_offset, radius*Sin(angle), rise, scale };

angle = pi/2.0;
Point(23) = { radius*Cos(angle)-center_offset, radius*Sin(angle), rise, scale };
Point(33) = { -radius*Cos(angle)+center_offset, radius*Sin(angle), rise, scale };

angle += pi/6.0;
Point(24) = { radius*Cos(angle)-center_offset, radius*Sin(angle), rise, scale };
Point(34) = { -radius*Cos(angle)+center_offset, radius*Sin(angle), rise, scale };

angle = pi;
Point(25) = { radius*Cos(angle)-center_offset, radius*Sin(angle), rise, scale };
Point(35) = { -radius*Cos(angle)+center_offset, radius*Sin(angle), rise, scale };

angle = pi + (pi/2.0) - (pi/6.0);
Point(26) = { radius*Cos(angle)-center_offset, radius*Sin(angle), rise, scale };
Point(36) = { -radius*Cos(angle)+center_offset, radius*Sin(angle), rise, scale };

angle = pi + (pi/2.0);
Point(27) = { radius*Cos(angle)-center_offset, radius*Sin(angle), rise, scale };
Point(37) = { -radius*Cos(angle)+center_offset, radius*Sin(angle), rise, scale };

angle = 2*pi - Acos( center_offset / radius );
Point(28) = { radius*Cos(angle)-center_offset, radius*Sin(angle), rise, scale };


rise = 1.0;

Point(41) = { -center_offset, 0.0, rise, scale };
Point(51) = { center_offset, 0.0, rise, scale };

angle = Acos( center_offset / radius );
Point(42) = { radius*Cos(angle)-center_offset, radius*Sin(angle), rise, scale };

angle = pi/2.0;
Point(43) = { radius*Cos(angle)-center_offset, radius*Sin(angle), rise, scale };
Point(53) = { -radius*Cos(angle)+center_offset, radius*Sin(angle), rise, scale };

angle += pi/6.0;
Point(44) = { radius*Cos(angle)-center_offset, radius*Sin(angle), rise, scale };
Point(54) = { -radius*Cos(angle)+center_offset, radius*Sin(angle), rise, scale };

angle = pi;
Point(45) = { radius*Cos(angle)-center_offset, radius*Sin(angle), rise, scale };
Point(55) = { -radius*Cos(angle)+center_offset, radius*Sin(angle), rise, scale };

angle = pi + (pi/2.0) - (pi/6.0);
Point(46) = { radius*Cos(angle)-center_offset, radius*Sin(angle), rise, scale };
Point(56) = { -radius*Cos(angle)+center_offset, radius*Sin(angle), rise, scale };

angle = pi + (pi/2.0);
Point(47) = { radius*Cos(angle)-center_offset, radius*Sin(angle), rise, scale };
Point(57) = { -radius*Cos(angle)+center_offset, radius*Sin(angle), rise, scale };

angle = 2*pi - Acos( center_offset / radius );
Point(48) = { radius*Cos(angle)-center_offset, radius*Sin(angle), rise, scale };


rise = 1.2;

Point(61) = { -center_offset, 0.0, rise, scale };
Point(71) = { center_offset, 0.0, rise, scale };

angle = Acos( center_offset / radius );
Point(62) = { radius*Cos(angle)-center_offset, radius*Sin(angle), rise, scale };

angle = pi/2.0;
Point(63) = { radius*Cos(angle)-center_offset, radius*Sin(angle), rise, scale };
Point(73) = { -radius*Cos(angle)+center_offset, radius*Sin(angle), rise, scale };

angle += pi/6.0;
Point(64) = { radius*Cos(angle)-center_offset, radius*Sin(angle), rise, scale };
Point(74) = { -radius*Cos(angle)+center_offset, radius*Sin(angle), rise, scale };

angle = pi;
Point(65) = { radius*Cos(angle)-center_offset, radius*Sin(angle), rise, scale };
Point(75) = { -radius*Cos(angle)+center_offset, radius*Sin(angle), rise, scale };

angle = pi + (pi/2.0) - (pi/6.0);
Point(66) = { radius*Cos(angle)-center_offset, radius*Sin(angle), rise, scale };
Point(76) = { -radius*Cos(angle)+center_offset, radius*Sin(angle), rise, scale };

angle = pi + (pi/2.0);
Point(67) = { radius*Cos(angle)-center_offset, radius*Sin(angle), rise, scale };
Point(77) = { -radius*Cos(angle)+center_offset, radius*Sin(angle), rise, scale };

angle = 2*pi - Acos( center_offset / radius );
Point(68) = { radius*Cos(angle)-center_offset, radius*Sin(angle), rise, scale };




Circle(101) = {2, 1, 3};
Circle(102) = {3, 1, 4};
Circle(103) = {4, 1, 5};
Circle(104) = {5, 1, 6};
Circle(105) = {6, 1, 7};
Circle(106) = {7, 1, 8};

Circle(107) = {22, 21, 23};
Circle(108) = {23, 21, 24};
Circle(109) = {24, 21, 25};
Circle(110) = {25, 21, 26};
Circle(111) = {26, 21, 27};
Circle(112) = {27, 21, 28};

Circle(113) = {42, 41, 43};
Circle(114) = {43, 41, 44};
Circle(115) = {44, 41, 45};
Circle(116) = {45, 41, 46};
Circle(117) = {46, 41, 47};
Circle(118) = {47, 41, 48};

Circle(119) = {62, 61, 63};
Circle(120) = {63, 61, 64};
Circle(121) = {64, 61, 65};
Circle(122) = {65, 61, 66};
Circle(123) = {66, 61, 67};
Circle(124) = {67, 61, 68};




Circle(201) = {2, 11, 13};
Circle(202) = {13, 11, 14};
Circle(203) = {14, 11, 15};
Circle(204) = {15, 11, 16};
Circle(205) = {16, 11, 17};
Circle(206) = {17, 11, 8};

Circle(207) = {22, 31, 33};
Circle(208) = {33, 31, 34};
Circle(209) = {34, 31, 35};
Circle(210) = {35, 31, 36};
Circle(211) = {36, 31, 37};
Circle(212) = {37, 31, 28};

Circle(213) = {42, 51, 53};
Circle(214) = {53, 51, 54};
Circle(215) = {54, 51, 55};
Circle(216) = {55, 51, 56};
Circle(217) = {56, 51, 57};
Circle(218) = {57, 51, 48};

Circle(219) = {62, 71, 73};
Circle(220) = {73, 71, 74};
Circle(221) = {74, 71, 75};
Circle(222) = {75, 71, 76};
Circle(223) = {76, 71, 77};
Circle(224) = {77, 71, 68};




Line(301) = {23,43};
Line(302) = {24,44};
Curve Loop(1) = {-114, -301,108, 302};
Surface(1)={1};

Line(303) = {26,46};
Line(304) = {27,47};
Curve Loop(2) = {-117, -303,111, 304};
Surface(2)={2};

Line(305) = {33,53};
Line(306) = {34,54};
Curve Loop(3) = {214, -306,-208, 305};
Surface(3)={3};

Line(307) = {36,56};
Line(308) = {37,57};
Curve Loop(4) = {217, -308,-211, 307};
Surface(4)={4};



Line(311) = {22,42};
Line(312) = {28,48};
Line(313) = {25,45};
Line(314) = {35,55};

Line(315) = {2,22};
Line(316) = {3,23};
Line(317) = {4,24};
Line(318) = {5,25};
Line(319) = {6,26};
Line(320) = {7,27};
Line(321) = {8,28};

Line(322) = {42,62};
Line(323) = {43,63};
Line(324) = {44,64};
Line(325) = {45,65};
Line(326) = {46,66};
Line(327) = {47,67};
Line(328) = {48,68};

Line(329) = {13,33};
Line(330) = {14,34};
Line(331) = {15,35};
Line(332) = {16,36};
Line(333) = {17,37};

Line(334) = {53,73};
Line(335) = {54,74};
Line(336) = {55,75};
Line(337) = {56,76};
Line(338) = {57,77};



Curve Loop(5) = {-107, -315,101, 316};
Curve Loop(6) = {-108, -316,102, 317};
Curve Loop(7) = {-109, -317,103, 318};
Curve Loop(8) = {-110, -318,104, 319};
Curve Loop(9) = {-111, -319,105, 320};
Curve Loop(10) = {-112, -320,106, 321};

Curve Loop(11) = {207, -329,-201, 315};
Curve Loop(12) = {208, -330,-202, 329};
Curve Loop(13) = {209, -331,-203, 330};
Curve Loop(14) = {210, -332,-204, 331};
Curve Loop(15) = {211, -333,-205, 332};
Curve Loop(16) = {212, -321,-206, 333};

Surface(5)={5};
Surface(6)={6};
Surface(7)={7};
Surface(8)={8};
Surface(9)={9};

Surface(10)={10};
Surface(11)={11};
Surface(12)={12};
Surface(13)={13};
Surface(14)={14};
Surface(15)={15};
Surface(16)={16};


Curve Loop(25) = {-119, -322,113, 323};
Curve Loop(26) = {-120, -323,114, 324};
Curve Loop(27) = {-121, -324,115, 325};
Curve Loop(28) = {-122, -325,116, 326};
Curve Loop(29) = {-123, -326,117, 327};
Curve Loop(30) = {-124, -327,118, 328};

Curve Loop(31) = {219, -334,-213, 322};
Curve Loop(32) = {220, -335,-214, 334};
Curve Loop(33) = {221, -336,-215, 335};
Curve Loop(34) = {222, -337,-216, 336};
Curve Loop(35) = {223, -338,-217, 337};
Curve Loop(36) = {224, -328,-218, 338};

Surface(25)={25};
Surface(26)={26};
Surface(27)={27};
Surface(28)={28};
Surface(29)={29};
Surface(30)={30};

Surface(31)={31};
Surface(32)={32};
Surface(33)={33};
Surface(34)={34};
Surface(35)={35};
Surface(36)={36};


Curve Loop(37) = {-113, -311,107, 301};
Curve Loop(38) = {-115, -302,109, 313};
Curve Loop(39) = {-116, -313,110, 303};
Curve Loop(40) = {-118, -304,112, 312};

Curve Loop(41) = {213, -305,-207, 311};
Curve Loop(42) = {215, -314,-209, 306};
Curve Loop(43) = {216, -307,-210, 314};
Curve Loop(44) = {218, -312,-212, 308};

Surface(37)={37};
Surface(38)={38};
Surface(39)={39};
Surface(40)={40};

Surface(41)={41};
Surface(42)={42};
Surface(43)={43};
Surface(44)={44};

Curve Loop(45)={119,120,121,122,123,124, -224,-223,-222,-221,-220,-219};
Plane Surface(45)={45};



length = 2.0;
Point(501) = { -1.1*center_offset, 0.0, 0.0, scale };
Point(502) = { -1.1*center_offset, 0.0, -1.0, scale };
Point(503) = { -1.1*center_offset, 0.0, -length, scale};

Ellipse(550) = { 3, 501,502, 503 };
Ellipse(551) = { 4, 501,502, 503 };
Ellipse(552) = { 5, 501,502, 503 };
Ellipse(553) = { 6, 501,502, 503 };
Ellipse(554) = { 7, 501,502, 503 };


Point(511) = { 1.1*center_offset, 0.0, 0.0, scale };
Point(512) = { 1.1*center_offset, 0.0, -1.0, scale };
Point(513) = { 1.1*center_offset, 0.0, -length, scale};

Ellipse(560) = { 13, 511,512, 513 };
Ellipse(561) = { 14, 511,512, 513 };
Ellipse(562) = { 15, 511,512, 513 };
Ellipse(563) = { 16, 511,512, 513 };
Ellipse(564) = { 17, 511,512, 513 };


Point(521) = { 0.0, 0.0, 0.0, scale };
Point(522) = { 0.0, 0.0, -1.0, scale };
Point(523) = { 0.0, 0.0, -length/3.0, scale};

Ellipse(570) = { 2, 521,522, 523 };
Ellipse(571) = { 8, 521,522, 523 };


Point(531) = { 0.0, 0.0, -1.2*length, scale };
Point(532) = { 0.0, 0.0, 1.0, scale };

Ellipse(580) = { 503, 531,532, 523 };
Ellipse(581) = { 513, 531,532, 523 };



Curve Loop(101) = {-102, 550, -551};
Curve Loop(102) = {-103, 551, -552};
Curve Loop(103) = {-104, 552, -553};
Curve Loop(104) = {-105, 553, -554};

Curve Loop(105) = {202, 561, -560};
Curve Loop(106) = {203, 562, -561};
Curve Loop(107) = {204, 563, -562};
Curve Loop(108) = {205, 564, -563};

Surface(101)={101};
Surface(102)={102};
Surface(103)={103};
Surface(104)={104};
Surface(105)={105};
Surface(106)={106};
Surface(107)={107};
Surface(108)={108};


Curve Loop(111) = {-101, 570, -580, -550};
Curve Loop(112) = {-106, 554, 580, -571};
Curve Loop(113) = {201, 560, 581, -570};
Curve Loop(114) = {206, 571, -581, -564};

Surface(111)={111};
Surface(112)={112};
Surface(113)={113};
Surface(114)={114};



Physical Surface("Panel1") = {1};
Physical Surface("Panel2") = {2};
Physical Surface("Panel3") = {3};
Physical Surface("Panel4") = {4};

Physical Surface("Top") = {45};

Physical Surface("LowerInner1") = {111,112};
Physical Surface("LowerInner2") = {113,114};

Physical Surface("Stripe1") = {102};
Physical Surface("Stripe2") = {106};



Surface Loop(1) = { 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45, 101, 102,103,104,105,106,107,108,111,112,113,114 };
Volume(1)={1};

Physical Volume("Tets")={1};


//Transfinite Curve{217}=5;
//Transfinite Curve{-308}=5;
//Transfinite Curve{-211}=5;
//Transfinite Curve{307}=5;

//Transfinite Surface{4} = { 56, 57, 37, 36 };

