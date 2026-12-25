package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Porbeagle, Heringshai, requin-taupe commun. A stout, warm-bodied hunter of cool seas with a white patch on its dorsal fin. */
public class Porbeagle extends WildFish
{
    public Porbeagle(EntityType<? extends Porbeagle> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PORBEAGLE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.porbeagle.";
    }
}
