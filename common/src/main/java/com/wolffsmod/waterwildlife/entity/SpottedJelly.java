package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Spotted jelly, Gepunktete Wurzelmundqualle, méduse pointillée. Keeps algae in its body and follows the sun. */
public class SpottedJelly extends WildJellyfish
{
    public SpottedJelly(EntityType<? extends SpottedJelly> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SPOTTED_JELLY;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.spotted_jelly.";
    }
}
