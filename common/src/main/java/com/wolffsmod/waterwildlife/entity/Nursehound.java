package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Nursehound, Großgefleckter Katzenhai, grande roussette. The big, large-spotted relative of the small-spotted catshark. */
public class Nursehound extends WildFish
{
    public Nursehound(EntityType<? extends Nursehound> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.NURSEHOUND;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.nursehound.";
    }
}
