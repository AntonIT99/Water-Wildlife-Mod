package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Old wife, Australischer Zebrafisch, vieille femme. Alone in its family; grinds its teeth when caught. */
public class OldWife extends WildFish
{
    public OldWife(EntityType<? extends OldWife> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.OLD_WIFE;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.old_wife.";
    }
}
