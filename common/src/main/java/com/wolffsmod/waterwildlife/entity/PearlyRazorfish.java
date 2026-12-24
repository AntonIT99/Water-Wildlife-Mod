package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Pearly razorfish, Schermesserfisch, rason. Flat as a blade; dives into the sand to sleep. */
public class PearlyRazorfish extends WildFish
{
    public PearlyRazorfish(EntityType<? extends PearlyRazorfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PEARLY_RAZORFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.pearly_razorfish.";
    }
}
