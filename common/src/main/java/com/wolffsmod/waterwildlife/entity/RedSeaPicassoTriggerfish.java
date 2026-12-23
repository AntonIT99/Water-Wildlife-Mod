package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Red Sea Picasso triggerfish, Rotmeer-Picasso-Drückerfisch, baliste Picasso arabe. */
public class RedSeaPicassoTriggerfish extends WildFish
{
    public RedSeaPicassoTriggerfish(EntityType<? extends RedSeaPicassoTriggerfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.RED_SEA_PICASSO_TRIGGERFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.red_sea_picasso_triggerfish.";
    }
}
