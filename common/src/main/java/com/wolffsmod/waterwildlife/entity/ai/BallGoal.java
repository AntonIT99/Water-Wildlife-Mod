package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.ecology.Guild;
import com.wolffsmod.waterwildlife.ecology.WaterEvent;
import com.wolffsmod.waterwildlife.entity.Attendance;
import com.wolffsmod.waterwildlife.entity.WildFish;

import net.minecraft.core.BlockPos;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.ai.goal.Goal;
import net.minecraft.world.phys.Vec3;

import java.util.EnumSet;

/**
 * Keeps the small fish of a bait ball in a dense, whirling ball. Each finds its own place from the time and its number alone, so that nobody
 * has to look for its neighbours: half a hundred fish doing that would cost more than all others around.
 */
public class BallGoal extends Goal
{
    /** Between neighbours, in body lengths. The real ones pack tighter, but there are thousands of them. */
    private static final double SPACING = 1.8;
    /** How the ball shrinks and hurries when a hunter strikes. */
    private static final double SCARED_SIZE = 0.75;
    private static final double SPEED = 1.6;
    private static final double SCARED_SPEED = 3.0;
    /** How far the fish aim ahead on their circle, as an angle. */
    private static final double AHEAD = 0.7;
    /** How far the whole ball wanders about its place, in blocks. */
    private static final double WANDERS = 3.0;
    private static final double RISES = 1.2;
    /** How far it gives way to a hunter. */
    private static final double GIVES_WAY = 1.5;
    private static final double GOLDEN = 0.618033988749895;

    private final WildFish fish;
    private final double radius;
    private final double height;

    public BallGoal(WildFish fish)
    {
        this.fish = fish;
        // Spread evenly over the ball by the number of the entity, which is as good as chance and costs nothing.
        double first = fish.getId() * GOLDEN % 1.0;
        double second = fish.getId() * GOLDEN * GOLDEN % 1.0;
        this.radius = Math.cbrt(0.1 + 0.9 * first);
        this.height = 2.0 * second - 1.0;
        setFlags(EnumSet.of(Flag.MOVE));
    }

    @Override
    public boolean canUse()
    {
        Attendance attendance = this.fish.attendance();
        return attendance != null && !attendance.isOver() && attendance.event() == WaterEvent.BAIT_BALL && attendance.place() != null && this.fish.species().habitat().guild() == Guild.SMALL_FISH
            && this.fish.isInWater() && !this.fish.isCaught();
    }

    @Override
    public void stop()
    {
        this.fish.halt();
    }

    @Override
    public void tick()
    {
        Vec3 threat = this.fish.threat();
        Vec3 centre = centre(this.fish.attendance().place(), this.fish.level().getGameTime());
        if (threat != null)
        {
            Vec3 away = centre.subtract(threat);
            if (away.lengthSqr() > 0.01 && away.length() < 2.0 * WANDERS)
                centre = centre.add(away.normalize().scale(GIVES_WAY));
        }
        double size = SPACING * 0.62 * this.fish.lengthInBlocks() * Math.cbrt(WaterEvent.BAIT_BALL.mostAnimals()) * (threat != null ? SCARED_SIZE : 1.0);
        double level = Math.sqrt(1.0 - this.height * this.height) * size * this.radius;
        double x = this.fish.getX() - centre.x;
        double z = this.fish.getZ() - centre.z;
        double angle = Math.atan2(z, x);
        // Those far off swim straight there, the others on along their circle.
        if (x * x + z * z < Mth.square(2.0 * size + 1.0))
            angle += AHEAD;
        this.fish.getMoveControl().setWantedPosition(centre.x + Math.cos(angle) * level, centre.y + this.height * size * this.radius, centre.z + Math.sin(angle) * level,
            Math.min(this.fish.burst(), threat != null ? SCARED_SPEED : SPEED));
    }

    private static Vec3 centre(BlockPos place, long time)
    {
        return Vec3.atCenterOf(place).add(Math.sin(time / 300.0) * WANDERS, Math.sin(time / 170.0) * RISES, Math.cos(time / 230.0) * WANDERS);
    }
}
