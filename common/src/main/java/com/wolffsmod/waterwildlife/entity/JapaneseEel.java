package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Japanese eel, Japanischer Aal, anguille du Japon. Plain eel that swims to the open Pacific to spawn once. */
public class JapaneseEel extends WildFish
{
    public JapaneseEel(EntityType<? extends JapaneseEel> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.JAPANESE_EEL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.japanese_eel.";
    }
}
