package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Pale chub, Drachenfisch, zacco pâle. The commonest fish of many East Asian streams. */
public class PaleChub extends WildFish
{
    public PaleChub(EntityType<? extends PaleChub> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PALE_CHUB;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.pale_chub.";
    }
}
