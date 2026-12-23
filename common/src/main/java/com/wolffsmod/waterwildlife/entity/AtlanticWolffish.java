package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Atlantic wolffish, Gestreifter Seewolf, loup atlantique. Lies among rocks and cracks shells. */
public class AtlanticWolffish extends WildFish
{
    public AtlanticWolffish(EntityType<? extends AtlanticWolffish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ATLANTIC_WOLFFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.atlantic_wolffish.";
    }
}
