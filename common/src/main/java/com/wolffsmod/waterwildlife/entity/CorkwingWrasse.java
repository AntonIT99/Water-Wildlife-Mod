package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Corkwing wrasse, Goldmaid, crénilabre mélops. The most common small wrasse of Channel shores; males build nests of seaweed. */
public class CorkwingWrasse extends WildFish
{
    public CorkwingWrasse(EntityType<? extends CorkwingWrasse> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CORKWING_WRASSE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.corkwing_wrasse.";
    }
}
