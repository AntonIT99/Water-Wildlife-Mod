package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Tropical two-wing flyingfish. Leaves the water when hunted and glides on its fins. */
public class TropicalTwoWingFlyingfish extends WildFish
{
    public TropicalTwoWingFlyingfish(EntityType<? extends TropicalTwoWingFlyingfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.TROPICAL_TWO_WING_FLYINGFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.tropical_two_wing_flyingfish.";
    }
}
