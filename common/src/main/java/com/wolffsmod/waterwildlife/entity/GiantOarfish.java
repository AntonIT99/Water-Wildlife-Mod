package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Giant oarfish, Riemenfisch, régalec. The longest of all bony fish, probably the sea serpent of old tales. */
public class GiantOarfish extends WildFish
{
    public GiantOarfish(EntityType<? extends GiantOarfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.GIANT_OARFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.giant_oarfish.";
    }
}
