package com.wolffsmod.waterwildlife.entity.ai;

import com.wolffsmod.waterwildlife.biology.SwimStyle;
import com.wolffsmod.waterwildlife.diving.Divers;
import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.world.Tank;

import net.minecraft.core.BlockPos;
import net.minecraft.world.entity.EntitySelector;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.entity.vehicle.Boat;

/** Watches for people who come too close, in open water and, with more patience, in a tank. Those that leap also fear boats. */
final class Wariness
{
    /** From one who swims calmly. Divers knows what else counts. */
    private static final double PLAYER_DISTANCE = 1.8;
    /** One that lies on the bottom trusts its camouflage until it is nearly touched. */
    static final double TRUST = 0.4;
    private static final double TOUCH = 0.3;
    private static final double BOAT_DISTANCE = 5.0;

    private final WildAnimal animal;
    /** How shy it is: a multiple of the distances at which most take fright. */
    private final double fear;

    Wariness(WildAnimal animal, double fear)
    {
        this.animal = animal;
        this.fear = fear;
    }

    private double fear()
    {
        return this.animal.posture().trustsCamouflage() ? Math.min(this.fear, TRUST) : this.fear;
    }

    /** Whether someone is too close now. Then it takes fright, and those around it too. */
    boolean takesFright()
    {
        Tank tank = this.animal.tank();
        if (tank != null)
            return isTouchedIn(tank);
        // Divers and boats come close to whales and whale sharks, which swim on. Only what hurts them drives them away.
        if (this.animal.biology().isHuge())
            return false;
        if (this.animal.biology().leap() != null && hearsBoat())
            return true;
        // Large sharks are used to being the largest around. Only one who hurts them or rushes at them drives them away.
        if (this.animal.biology().swimStyle() == SwimStyle.ROVING)
            return false;
        Player player = Divers.tooClose(this.animal, PLAYER_DISTANCE * fear());
        if (player == null)
            return false;
        this.animal.startle(player.position());
        return true;
    }

    /** The oars frighten it, whoever holds them. The server does not know how fast a boat is that a player steers. */
    private boolean hearsBoat()
    {
        for (Boat boat : this.animal.level().getEntitiesOfClass(Boat.class, this.animal.getBoundingBox().inflate(BOAT_DISTANCE)))
        {
            if (boat.getPaddleState(Boat.PADDLE_LEFT) || boat.getPaddleState(Boat.PADDLE_RIGHT))
            {
                this.animal.startle(boat.position());
                return true;
            }
        }
        return false;
    }

    /** It has got used to people. Only one who swims right up to it in its own water is too much. */
    private boolean isTouchedIn(Tank tank)
    {
        Player player = this.animal.level().getNearestPlayer(this.animal.getX(), this.animal.getY(), this.animal.getZ(), PLAYER_DISTANCE + 1.0, EntitySelector.NO_CREATIVE_OR_SPECTATOR);
        if (player == null || !tank.contains(player.blockPosition()) && !tank.contains(BlockPos.containing(player.getEyePosition()))
            || !player.getBoundingBox().inflate(fear() * TOUCH).intersects(this.animal.getBoundingBox()))
            return false;
        this.animal.startle(player.position());
        return true;
    }
}
