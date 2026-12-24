package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Greater amberjack, Große Bernsteinmakrele, sériole couronnée. Large jack with a dark band through the eye. */
public class GreaterAmberjack extends WildFish
{
    public GreaterAmberjack(EntityType<? extends GreaterAmberjack> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GREATER_AMBERJACK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.greater_amberjack.";
    }
}
