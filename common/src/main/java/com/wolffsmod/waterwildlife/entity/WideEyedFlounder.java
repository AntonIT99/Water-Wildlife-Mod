package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Wide-eyed flounder, Weitaugenbutt, rombou. Lies on sand, and the eyes of males stand far apart. */
public class WideEyedFlounder extends WildFish
{
    public WideEyedFlounder(EntityType<? extends WideEyedFlounder> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.WIDE_EYED_FLOUNDER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.wide_eyed_flounder.";
    }
}
