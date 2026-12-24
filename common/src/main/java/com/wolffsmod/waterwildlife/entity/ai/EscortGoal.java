package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.biology.Escort;
import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.entity.WildFish;
import com.wolffsmod.waterwildlife.platform.WildlifeConfig;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.tags.FluidTags;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.phys.Vec3;

import java.util.Comparator;
import java.util.EnumSet;

/**
 * Swims along beside a much larger animal.
 *
 * <p>
 * Only the leader of a shoal does. The others keep to their leader by the {@link ShoalGoal}, and so all of them escort the same one.
 */
public class EscortGoal extends Goal
{
    private static final int SEARCH_INTERVAL = 200;
    private static final double SIGHT = 16.0;
    private static final double LOST_DISTANCE = 24.0;
    /** Between the flank of the other and the leader, in lengths of the leader: room for those that swim around it. */
    private static final double BESIDE = 2.0;
    /** How far before the middle of the other its place may be, as a share of the other's length. Its shoal trails behind it and so fills the flank. */
    private static final double ALONG_MIN = 0.2;
    private static final double ALONG_MAX = 0.55;
    /** It aims where the other will be after so many ticks, or it would trail behind. */
    private static final double AHEAD = 20.0;

    private final WildFish fish;
    private final Escort escort;
    @Nullable
    private WildAnimal host;
    private int untilSearch;
    private int untilNewPlace;
    private int side = 1;
    private double along;

    public EscortGoal(WildFish fish, Escort escort)
    {
        this.fish = fish;
        this.escort = escort;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        if (this.fish.leader() != null || !this.fish.isInWater() || this.untilSearch-- > 0)
            return false;
        this.untilSearch = reducedTickDelay(SEARCH_INTERVAL / 2 + this.fish.getRandom().nextInt(SEARCH_INTERVAL));
        if (!WildlifeConfig.animalsEscort())
            return false;
        this.host = this.fish.level().getEntitiesOfClass(WildAnimal.class, this.fish.getBoundingBox().inflate(SIGHT), this::suits).stream().min(Comparator.comparingDouble(this.fish::distanceToSqr))
            .orElse(null);
        return this.host != null;
    }

    private boolean suits(WildAnimal other)
    {
        return other.isAlive() && other.isInWater() && !other.isCaught() && this.escort.suits(this.fish.length(), other.biology(), other.length())
            && (this.fish.tank() == null || this.fish.tank().contains(other.blockPosition()));
    }

    @Override
    public boolean canContinueToUse()
    {
        return this.host != null && this.fish.leader() == null && this.fish.isInWater() && suits(this.host) && this.fish.distanceToSqr(this.host) < Mth.square(LOST_DISTANCE)
            && WildlifeConfig.animalsEscort();
    }

    @Override
    public void start()
    {
        this.untilNewPlace = 0;
        this.fish.halt();
    }

    @Override
    public void stop()
    {
        this.host = null;
        // After a meal or a fright the other is still near.
        this.untilSearch = 0;
        this.fish.halt();
    }

    @Override
    public void tick()
    {
        if (this.host == null)
            return;
        if (this.untilNewPlace-- <= 0)
        {
            this.untilNewPlace = adjustedTickDelay(200 + this.fish.getRandom().nextInt(400));
            this.side = this.fish.getRandom().nextBoolean() ? 1 : -1;
            this.along = Mth.lerp(this.fish.getRandom().nextDouble(), ALONG_MIN, ALONG_MAX);
        }
        if (!this.fish.getNavigation().isDone())
            return;

        Vec3 target = place(this.host);
        if (!this.fish.level().getFluidState(BlockPos.containing(target)).is(FluidTags.WATER))
            target = this.host.position();
        double distance = target.distanceTo(this.fish.position());
        if (this.fish.horizontalCollision && distance > 1.0)
        {
            this.fish.getNavigation().moveTo(this.host, 0.6 * this.fish.burst());
            return;
        }
        double lengthsAway = distance / this.fish.lengthInBlocks();
        if (lengthsAway > 0.6)
            this.fish.getMoveControl().setWantedPosition(target.x, target.y, target.z, Mth.clamp(0.5 + 0.35 * lengthsAway, 0.5, 0.6 * this.fish.burst()));
    }

    /** Beside its flank. */
    private Vec3 place(WildAnimal other)
    {
        Vec3 forward = Vec3.directionFromRotation(0.0F, other.getYRot());
        double aside = this.side * (0.5 * other.biology().bodyWidth() * other.lengthInBlocks() + BESIDE * this.fish.lengthInBlocks());
        // Its speed as vanilla knows it lacks the swimming.
        Vec3 way = other.position().subtract(other.xOld, other.yOld, other.zOld);
        return other.position().add(way.scale(AHEAD)).add(forward.scale(this.along * other.lengthInBlocks())).add(-forward.z * aside, 0.5 * other.getBbHeight(), forward.x * aside);
    }
}
