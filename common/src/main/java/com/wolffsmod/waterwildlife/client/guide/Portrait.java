package com.wolffsmod.waterwildlife.client.guide;

import com.mojang.blaze3d.platform.Lighting;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.math.Axis;
import com.wolffsmod.waterwildlife.biology.BodyPlan;
import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.entity.WildJellyfish;
import com.wolffsmod.waterwildlife.registry.WildSpecies;
import org.joml.Vector3f;

import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.Font;
import net.minecraft.client.gui.GuiGraphics;
import net.minecraft.client.renderer.LightTexture;
import net.minecraft.client.renderer.entity.EntityRenderDispatcher;
import net.minecraft.network.chat.Component;
import net.minecraft.util.Mth;
import net.minecraft.world.level.Level;
import net.minecraft.world.phys.Vec3;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * A living picture of a species, both sexes if they look different, or else its rare colours beside the usual ones, and a young one if it has
 * colours of its own: the real model, swimming on the spot, or no more than its outline.
 */
final class Portrait
{
    /** Side on, so that the whole fish shows, but turning a little to either side, so that its body does. */
    private static final float SIDE = 90.0F;
    private static final float TURN = 22.0F;
    private static final float TURN_TICKS = 160.0F;
    /** How far a flatfish is tipped towards the reader, who would see no more than its edge otherwise. */
    private static final float TIP = 60.0F;
    /** A crab shows its back as well as its claws. */
    private static final float TIP_OF_CRAB = 35.0F;
    /** That then takes up so much of the page, as a multiple of the width of its shell. */
    private static final double CRAB_HEIGHT = 1.3;
    /** The same for those that stand high on their legs, or hold very long claws ahead. */
    private static final Map<String, Double> TALL_CRABS = Map.of("Paralithodes camtschaticus", 1.8, "Lithodes santolla", 1.9, "Macrocheira kaempferi", 2.3, "Maja brachydactyla", 1.8);
    private static final double SEA_SPIDER_HEIGHT = 0.72;
    /** Its shell is best seen a little from above, which makes it look this high, as a share of the shell's length. */
    private static final float TIP_OF_TURTLE = 30.0F;
    private static final double TURTLE_HEIGHT = 0.95;
    /** How far the snout of a ray lies ahead of the point it turns about, and the tip of its tail behind it, as a multiple of the width of its disc. */
    private static final double RAY_SNOUT = 0.7;
    private static final double RAY_TAIL = 1.2;
    /** Those with a longer tail, or a mere stub of one, by their Latin names. */
    private static final Map<String, Double> LONG_TAILS = Map.of("Taeniura lymma", 1.6, "Aetobatus narinari", 1.6, "Urogymnus polylepis", 1.6, "Myliobatis aquila", 1.6, "Gymnura altavela", 0.35,
        "Neotrygon caeruleopunctata", 1.5);
    /** How far the tusk or the long claws of a male reach ahead of it, as a share of its length, which does not count them. */
    private static final Map<String, Double> TUSKS = Map.of("Monodon monoceros", 0.44, "Macrobrachium rosenbergii", 0.65);
    /** How high the tip of a male's fin stands above the ground, if it rises far above the body, as a share of its length. */
    private static final Map<String, Double> SAILS = Map.of("Callionymus lyra", 0.55);
    /** The same for a fin that rises as high in both sexes. */
    private static final Map<String, Double> CRESTS = Map.of("Gobius niger", 0.45);
    /** The same for antennae so long that they would lie over the text of the other page. */
    private static final Map<String, Double> ANTENNAE = Map.of("Palinurus elephas", 0.8, "Panulirus versicolor", 0.8, "Jasus frontalis", 0.7, "Kryptopterus vitreolus", 0.25, "Nephrops norvegicus",
        0.5, "Stenopus hispidus", 0.4, "Macrobrachium rosenbergii", 0.2);
    /** The span of a crab, squat lobster or octopus whose legs, claws or arms reach out much further than those of others, as a multiple of its length. */
    private static final Map<String, Double> LONG_LEGS = Map.of("Chionoecetes opilio", 5.3, "Maja brachydactyla", 3.6, "Galathea strigosa", 2.1, "Eledone moschata", 1.0, "Callistoctopus macropus",
        0.9);
    /** How far the longer arms of a squid put its two ends beyond those of other squids, as a share of its mantle's length. The model turns about its middle, so both ends move. */
    private static final Map<String, Double> LONG_ARMS = Map.of("Architeuthis dux", 0.33, "Paralithodes camtschaticus", 4.4, "Macrocheira kaempferi", 5.3);
    /** How far the tentacles of a jellyfish, which it has drawn in for its picture, hang below the bell at most, as a share of its width. */
    private static final double DRAWN_IN = 1.2;
    /** The same where they hang freely. Some reach thirty times as far, and the bell would be a dot above them. */
    private static final double HANGING_FREELY = 4.0;
    /** Seen a little from above, a cuttlefish shows its back and the fins along it. That makes it look this high, as a share of its mantle's length. */
    private static final float TIP_OF_CUTTLEFISH = 25.0F;
    private static final double CUTTLEFISH_HEIGHT = 0.5;
    /** A crayfish shows its back and both claws, a newt its legs. Again with how high that makes them look, as a share of their length. */
    private static final float TIP_OF_CRAYFISH = 45.0F;
    private static final double CRAYFISH_HEIGHT = 0.6;
    private static final float TIP_OF_NEWT = 20.0F;
    /** For what is flat but not so flat that it had to be seen from above, and how high it is then, in body lengths. */
    private static final float TIP_OF_FLAT = 45.0F;
    private static final double FLAT_HEIGHT = 0.7;
    /** Fish as broad as a ray that swim like others: from the side nobody would see their shape. Again with how high they look, in body lengths. */
    private static final Map<String, Double> BROAD_FISH = Map.of("Squatina squatina", 0.5);
    private static final double URCHIN_HEIGHT = 1.6;
    /** The same for those with much longer spines, by their Latin names. */
    private static final Map<String, Double> LONG_SPINES = Map.of("Diadema setosum", 2.7);
    private static final double HERMIT_CRAB_HEIGHT = 2.2;
    /** The tail spine of a horseshoe crab reaches beyond the shell that its extent covers, in body lengths. */
    private static final double HORSESHOE_CRAB_TAIL = 0.69;
    private static final double NEWT_HEIGHT = 0.3;
    /** The feelers of a prawn reach far ahead of its body and above it, again as shares of its length. */
    private static final double PRAWN_FEELERS = 0.75;
    private static final double PRAWN_HEIGHT = 0.6;
    private static final double IN_FRONT_OF_PAGE = 100.0;
    /** From above and in front. Vanilla's own lights for a menu differ between the versions, as does what they expect of the model. */
    private static final Vector3f LIGHT = new Vector3f(0.2F, -1.0F, 1.0F).normalize();
    private static final Vector3f SECOND_LIGHT = new Vector3f(-0.2F, -1.0F, 0.0F).normalize();

    /** A young one is drawn at least so long, as a share of the adult's length, or nobody would see its colours. */
    private static final double SMALLEST_YOUNG = 0.4;

    /** What each of two animals leaves of its share of the picture for its sign. */
    private static final int SIGN_WIDTH = 8;
    private static final Component FEMALE = Component.literal("\u2640");
    private static final Component MALE = Component.literal("\u2642");

    private final WildSpecies species;
    /** One, or a female and a male of a species whose sexes look different, or one of the usual and one of a rare colour; then perhaps a young one. */
    private final List<WildAnimal> fish = new ArrayList<>();
    private final boolean outline;
    /** 0 if the first two are no pair, which then have no signs. */
    private final int signWidth;
    private int ticks;

    Portrait(WildSpecies species, Level level, boolean outline)
    {
        this.species = species;
        this.outline = outline;
        FishBiology biology = species.biology();
        this.fish.add(create(species, level, biology.femaleExample()));
        if (biology.hasMaleColours())
            this.fish.add(create(species, level, biology.maleExample()));
        else if (!outline && !biology.variants().isEmpty())
        {
            WildAnimal rare = create(species, level, biology.typicalLength());
            rare.setVariant(biology.variants().get(0));
            this.fish.add(rare);
        }
        if (!outline && biology.hasYoungColours() && biology.variants().isEmpty())
            this.fish.add(create(species, level, biology.youngExample()));
        this.signWidth = biology.hasMaleColours() ? SIGN_WIDTH : 0;
    }

    static WildAnimal create(WildSpecies species, Level level, double length)
    {
        WildAnimal one = species.type().get().create(level);
        one.setLength(length);
        one.showInBook();
        return one;
    }

    WildSpecies species()
    {
        return this.species;
    }

    /** The animation follows the age of the fish, and these are in no world that would let them grow older. */
    void tick()
    {
        this.ticks++;
        this.fish.forEach(one -> one.tickCount++);
    }

    /** Fills a box, as far as the shape of the fish allows. Several share it, at their true sizes but for the smallest young. */
    void draw(GuiGraphics graphics, int x, int y, int width, int height, float partialTick)
    {
        // Long fish have more room one above the other, high ones side by side.
        List<Box> boxes = stacked(this.fish, width, height);
        List<List<Box>> others = new ArrayList<>(List.of(beside(this.fish, width, height)));
        if (this.fish.size() == 3)
            others.add(besideThePair(width, height));
        for (List<Box> other : others)
        {
            if (scale(other) > scale(boxes))
                boxes = other;
        }
        double scale = scale(boxes);
        Font font = Minecraft.getInstance().font;
        for (int i = 0; i < boxes.size(); i++)
        {
            Box box = boxes.get(i);
            double middle = box.y + box.height / 2.0;
            draw(graphics, box.fish, x + box.x + (box.width + this.signWidth) / 2.0, y + middle, scale * enlarged(box.fish), partialTick);
            // The first is the female and the second the male, if they are a pair.
            if (this.signWidth > 0 && i < 2)
                graphics.drawString(font, i == 0 ? FEMALE : MALE, x + (int) box.x, box.height < height ? y + (int) middle - font.lineHeight / 2 : y, Print.FADED_INK, false);
        }
    }

    /** The part of the picture that one animal gets, with its sign. */
    private record Box(WildAnimal fish, double x, double y, double width, double height)
    {}

    private List<Box> stacked(List<WildAnimal> animals, double width, double height)
    {
        List<Box> boxes = new ArrayList<>();
        double all = animals.stream().mapToDouble(this::drawnLength).sum();
        double start = 0.0;
        for (WildAnimal one : animals)
        {
            double part = height * drawnLength(one) / all;
            boxes.add(new Box(one, 0.0, start, width, part));
            start += part;
        }
        return boxes;
    }

    private List<Box> beside(List<WildAnimal> animals, double width, double height)
    {
        List<Box> boxes = new ArrayList<>();
        double all = animals.stream().mapToDouble(this::drawnLength).sum();
        double start = 0.0;
        for (WildAnimal one : animals)
        {
            double part = width * drawnLength(one) / all;
            boxes.add(new Box(one, start, 0.0, part, height));
            start += part;
        }
        return boxes;
    }

    /** Female and male one above the other, and the young one to their right. */
    private List<Box> besideThePair(double width, double height)
    {
        WildAnimal young = this.fish.get(2);
        double longest = Math.max(drawnLength(this.fish.get(0)), drawnLength(this.fish.get(1)));
        double column = (width - this.signWidth) * drawnLength(young) / (longest + drawnLength(young));
        List<Box> boxes = stacked(this.fish.subList(0, 2), width - column, height);
        // It has no sign, so its box begins that much further to the left.
        boxes.add(new Box(young, width - column - this.signWidth, 0.0, column + this.signWidth, height));
        return boxes;
    }

    /** Pixels per block at which each fits its box. */
    private double scale(List<Box> boxes)
    {
        return boxes.stream().mapToDouble(box -> scale(box.fish, box.width - this.signWidth, box.height) / enlarged(box.fish)).min().orElseThrow();
    }

    private double drawnLength(WildAnimal one)
    {
        return one.length() * enlarged(one);
    }

    private double enlarged(WildAnimal one)
    {
        return one.biology().isYoung(one.length()) ? Math.max(1.0, SMALLEST_YOUNG * this.fish.get(0).length() / one.length()) : 1.0;
    }

    /** Pixels per block at which this fish just fits. */
    static double scale(WildAnimal fish, double width, double height)
    {
        Extent extent = extent(fish);
        return Math.min(width / extent.width(), height / extent.height());
    }

    /**
     * The room that the picture of an animal needs, and how far its middle lies from the point it turns about, all in blocks.
     */
    record Extent(double width, double height, double ahead, double up)
    {}

    static Extent extent(WildAnimal fish)
    {
        double tall = switch (fish.biology().body())
        {
            case FLATFISH, RAY, SEA_SLUG -> fish.biology().bodyWidth() * fish.lengthInBlocks();
            case CRAB, SWIMMING_CRAB -> TALL_CRABS.getOrDefault(fish.biology().scientificName(), CRAB_HEIGHT) * fish.lengthInBlocks();
            case TURTLE -> TURTLE_HEIGHT * fish.lengthInBlocks();
            case CUTTLEFISH, SQUID -> CUTTLEFISH_HEIGHT * fish.lengthInBlocks();
            case STARFISH -> fish.lengthInBlocks();
            case SEA_SPIDER -> SEA_SPIDER_HEIGHT * fish.lengthInBlocks();
            case URCHIN -> LONG_SPINES.getOrDefault(fish.biology().scientificName(), URCHIN_HEIGHT) * fish.lengthInBlocks();
            case HORSESHOE_CRAB, ISOPOD, SCALLOP -> FLAT_HEIGHT * fish.lengthInBlocks();
            case HERMIT_CRAB -> HERMIT_CRAB_HEIGHT * fish.lengthInBlocks();
            case CRAYFISH -> CRAYFISH_HEIGHT * fish.lengthInBlocks();
            case NEWT -> NEWT_HEIGHT * fish.lengthInBlocks();
            case PRAWN, SAND_PRAWN -> PRAWN_HEIGHT * fish.lengthInBlocks();
            default -> Math.max(fish.getBbHeight() + hanging(fish) + rising(fish), BROAD_FISH.getOrDefault(fish.biology().scientificName(), 0.0) * fish.lengthInBlocks());
        };
        return new Extent(1.05 * (ahead(fish) + behind(fish)), 1.3 * tall, (ahead(fish) - behind(fish)) / 2.0, (fish.getBbHeight() + rising(fish) - hanging(fish)) / 2.0);
    }

    /** How far it reaches ahead of the point it turns about, in blocks. */
    private static double ahead(WildAnimal fish)
    {
        if (isRay(fish))
            return RAY_SNOUT * fish.lengthInBlocks();
        if (fish.biology().body().isPrawn())
            return (PRAWN_FEELERS + ANTENNAE.getOrDefault(fish.biology().scientificName(), 0.0)) * fish.lengthInBlocks();
        double tusk = fish.isMale() ? TUSKS.getOrDefault(fish.biology().scientificName(), 0.0) : 0.0;
        double antennae = ANTENNAE.getOrDefault(fish.biology().scientificName(), 0.0);
        return halfLength(fish) + (tusk + antennae) * fish.lengthInBlocks();
    }

    /** How far it reaches behind that point. */
    private static double behind(WildAnimal fish)
    {
        if (fish.biology().body() == BodyPlan.HORSESHOE_CRAB)
            return HORSESHOE_CRAB_TAIL * fish.lengthInBlocks();
        return isRay(fish) ? rayTail(fish) * fish.lengthInBlocks() : halfLength(fish);
    }

    private static double across(WildAnimal fish)
    {
        Double legs = LONG_LEGS.get(fish.biology().scientificName());
        return legs == null ? fish.bodyLength() : legs * fish.lengthInBlocks();
    }

    private static double halfLength(WildAnimal fish)
    {
        return across(fish) / 2.0 + LONG_ARMS.getOrDefault(fish.biology().scientificName(), 0.0) * fish.lengthInBlocks();
    }

    private static boolean isRay(WildAnimal fish)
    {
        return fish.biology().body() == BodyPlan.RAY;
    }

    private static double rayTail(WildAnimal fish)
    {
        return LONG_TAILS.getOrDefault(fish.biology().scientificName(), RAY_TAIL);
    }

    /** What of the picture hangs below the body itself, in blocks. */
    private static double hanging(WildAnimal fish)
    {
        return fish instanceof WildJellyfish jellyfish ? Math.min(jellyfish.tentacleReach(), (fish.shownMovement() == null ? DRAWN_IN : HANGING_FREELY) * fish.lengthInBlocks()) : 0.0;
    }

    /** What of the picture stands above the body itself, in blocks. */
    private static double rising(WildAnimal fish)
    {
        double crest = CRESTS.getOrDefault(fish.biology().scientificName(), 0.0);
        double sail = fish.isMale() ? SAILS.getOrDefault(fish.biology().scientificName(), crest) : crest;
        return Math.max(0.0, sail * fish.lengthInBlocks() - fish.getBbHeight());
    }

    /** From where it shows most of itself: side on, but a crab looks at the reader. */
    static float facing(WildAnimal fish)
    {
        BodyPlan body = fish.biology().body();
        return body == BodyPlan.CRAB || body == BodyPlan.SWIMMING_CRAB ? 0.0F : SIDE;
    }

    /** How far it is tipped towards the reader for the same reason. */
    static float tip(WildAnimal fish)
    {
        return switch (fish.biology().body())
        {
            case FLATFISH, RAY, STARFISH, SEA_SLUG -> TIP;
            case CRAB, SWIMMING_CRAB, SEA_SPIDER -> TIP_OF_CRAB;
            case HORSESHOE_CRAB, ISOPOD, SCALLOP, URCHIN -> TIP_OF_FLAT;
            case SEA_CUCUMBER, HERMIT_CRAB, SEA_SNAIL -> TIP_OF_NEWT;
            case TURTLE -> TIP_OF_TURTLE;
            case CUTTLEFISH, SQUID -> TIP_OF_CUTTLEFISH;
            case CRAYFISH -> TIP_OF_CRAYFISH;
            case NEWT -> TIP_OF_NEWT;
            default -> BROAD_FISH.containsKey(fish.biology().scientificName()) ? TIP_OF_FLAT : 0.0F;
        };
    }

    private void draw(GuiGraphics graphics, WildAnimal fish, double x, double y, double scale, float partialTick)
    {
        float yaw = facing(fish) + TURN * Mth.sin((this.ticks + partialTick) * Mth.TWO_PI / TURN_TICKS);
        // Or what was drawn before would become an outline too.
        graphics.flush();
        if (this.outline)
            RenderSystem.setShaderColor(0.0F, 0.0F, 0.0F, 1.0F);
        draw(graphics, fish, x, y, IN_FRONT_OF_PAGE, scale, yaw, tip(fish), partialTick);
        RenderSystem.setShaderColor(1.0F, 1.0F, 1.0F, 1.0F);
    }

    /**
     * Draws one animal around a point of the screen.
     *
     * @param depth
     *            how far in front of the screen that point is, in pixels. What lies behind the screen itself is not drawn
     * @param scale
     *            pixels per block
     */
    static void draw(GuiGraphics graphics, WildAnimal fish, double x, double y, double depth, double scale, float yaw, float tip, float partialTick)
    {
        turn(fish, yaw);
        PoseStack pose = graphics.pose();
        pose.pushPose();
        pose.translate(x, y, depth);
        // On a screen, down is up. The normals are mirrored too, because GeckoLib tells by them which side of a fin the reader sees.
        pose.last().pose().scale((float) scale, (float) scale, (float) -scale);
        pose.last().normal().scale(1.0F, 1.0F, -1.0F);
        pose.mulPose(Axis.ZP.rotationDegrees(180.0F));
        pose.mulPose(Axis.XP.rotationDegrees(-tip));
        Extent extent = extent(fish);
        Vec3 toMiddle = Vec3.directionFromRotation(0.0F, fish.getYRot()).scale(-extent.ahead());
        pose.translate(toMiddle.x, -extent.up(), toMiddle.z);

        graphics.flush();
        RenderSystem.setShaderLights(LIGHT, SECOND_LIGHT);
        EntityRenderDispatcher dispatcher = Minecraft.getInstance().getEntityRenderDispatcher();
        dispatcher.setRenderShadow(false);
        RenderSystem.runAsFancy(() -> dispatcher.render(fish, 0.0, 0.0, 0.0, 0.0F, partialTick, pose, graphics.bufferSource(), LightTexture.FULL_BRIGHT));
        graphics.flush();
        dispatcher.setRenderShadow(true);
        Lighting.setupFor3DItems();
        pose.popPose();
    }

    private static void turn(WildAnimal fish, float yaw)
    {
        fish.setYRot(yaw);
        fish.yRotO = yaw;
        fish.yBodyRot = yaw;
        fish.yBodyRotO = yaw;
        fish.yHeadRot = yaw;
        fish.yHeadRotO = yaw;
    }
}
