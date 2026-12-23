package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Arctic grayling, Arktische Äsche, ombre arctique. Its dorsal fin is a sail with rows of coloured spots. */
public class ArcticGrayling extends WildFish
{
    public ArcticGrayling(EntityType<? extends ArcticGrayling> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ARCTIC_GRAYLING;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.arctic_grayling.";
    }
}
