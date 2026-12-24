package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Atlantic salmon, Atlantischer Lachs, saumon atlantique. Silver; the spawning male is bronze with a hooked jaw. */
public class AtlanticSalmon extends WildFish
{
    public AtlanticSalmon(EntityType<? extends AtlanticSalmon> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ATLANTIC_SALMON;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.atlantic_salmon.";
    }
}
