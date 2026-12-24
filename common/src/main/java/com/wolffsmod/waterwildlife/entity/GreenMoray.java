package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Green moray, Grüne Muräne, murène verte. One of the largest morays of the Atlantic, which hunts the reef by night. */
public class GreenMoray extends WildFish
{
    public GreenMoray(EntityType<? extends GreenMoray> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GREEN_MORAY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.green_moray.";
    }
}
